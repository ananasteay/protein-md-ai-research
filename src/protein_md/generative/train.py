import json
import time
from pathlib import Path

import numpy as np
import torch

from .. import config
from ..provenance import git_state, sha256, utc_now, write_json
from . import data, reference
from .energy import OpenMMEnergy, reduced_energy, soft_cap
from .model import InternalFlow


def output_dir(cfg: dict, name: str) -> Path:
    return config.path(cfg["train"]["output_dir"]) / name


def build_model(cfg: dict, zmat, internal_train: torch.Tensor, gaussian: bool = False) -> InternalFlow:
    torch.manual_seed(cfg["model"]["seed"])
    return InternalFlow(zmat, internal_train, cfg["model"]["n_layers"], cfg["model"]["hidden"], gaussian)


def load_model(cfg: dict, path: Path) -> InternalFlow:
    zmat, _ = data.zmatrix_for(cfg)
    ckpt = torch.load(path, weights_only=False)
    dummy = torch.randn(16, zmat.dim, dtype=torch.float64)
    model = build_model(cfg, zmat, dummy, gaussian=ckpt["gaussian"])
    model.load_state_dict(ckpt["model"])
    return model.eval()


def _provenance(cfg: dict) -> dict:
    files = {i: reference.trajectory_path(cfg, i) for k in ("train", "dev", "test") for i in cfg["reference"][k]}
    return {"git": git_state(config.ROOT), "reference_sha256": {str(i): sha256(p) for i, p in files.items() if p.exists()}}


class JsonLog:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path

    def write(self, **record):
        record["time"] = utc_now()
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)


def save_checkpoint(path: Path, **payload):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def nll(model: InternalFlow, internal: torch.Tensor, batch: int = 4096) -> float:
    with torch.no_grad():
        return float(torch.cat([-model.log_prob_internal(b) for b in internal.split(batch)]).mean())


def nll_epoch(model: InternalFlow, opt: torch.optim.Optimizer, train: torch.Tensor, batch_size: int,
              generator: torch.Generator, clip: float = 10.0) -> float:
    """One shuffled pass of maximum-likelihood updates; returns the mean training NLL of the epoch."""
    model.train()
    losses = []
    for idx in torch.randperm(len(train), generator=generator).split(batch_size):
        loss = -model.log_prob_internal(train[idx]).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def mixed_step(model: InternalFlow, opt: torch.optim.Optimizer, train: torch.Tensor, energy: OpenMMEnergy,
               generator: torch.Generator, *, batch_size: int, kl_weight: float, nll_weight: float,
               energy_cap: float, clip: float = 10.0) -> dict:
    """One update of nll_weight * NLL(reference batch) + kl_weight * E_z[soft_cap(u(T(z))) + log q(T(z))]."""
    model.train()
    idx = torch.randint(len(train), (batch_size,), generator=generator)
    loss_nll = -model.log_prob_internal(train[idx]).mean()
    x, log_q, valid = model.transform(model.base_noise(batch_size, generator))
    t0 = time.time()
    u = reduced_energy(x, energy)
    energy_s = time.time() - t0
    ok = valid & torch.isfinite(u) & torch.isfinite(log_q)
    loss_kl = (soft_cap(u, energy_cap) + log_q)[ok].mean()
    loss = nll_weight * loss_nll + kl_weight * loss_kl
    opt.zero_grad()
    skipped = True
    if torch.isfinite(loss):
        loss.backward()
        if torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), clip)):
            opt.step()
            skipped = False
    return {"nll": loss_nll.item(), "kl": loss_kl.item(), "mean_u": u[ok].mean().item(),
            "valid_fraction": ok.double().mean().item(), "skipped": skipped, "energy_s": energy_s}


def fit_nll(cfg: dict, model: InternalFlow, train: torch.Tensor, dev: torch.Tensor, name: str = "nll") -> Path:
    """Maximum-likelihood training with dev-based early stopping; resumes from last.pt and keeps best.pt."""
    hp, out = cfg["train"]["nll"], output_dir(cfg, name)
    log = JsonLog(out / "log.jsonl")
    best, last, done = out / "best.pt", out / "last.pt", out / "complete.json"
    if done.exists():
        return best
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=hp["epochs"], eta_min=hp["lr"] * 0.01)
    start, best_dev, stale = 0, float("inf"), 0
    if last.exists():
        ckpt = torch.load(last, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        start, best_dev, stale = ckpt["epoch"], ckpt["best_dev"], ckpt["stale"]
        log.write(event="resume", epoch=start)
    gen = torch.Generator().manual_seed(cfg["train"]["seed"])
    for _ in range(start):  # keep the shuffling stream aligned with an uninterrupted run
        torch.randperm(len(train), generator=gen)
    t0 = time.time()
    for epoch in range(start, hp["epochs"]):
        train_nll = nll_epoch(model, opt, train, cfg["train"]["batch_size"], gen)
        sched.step()
        model.eval()
        dev_nll = nll(model, dev)
        improved = dev_nll < best_dev
        if improved:
            best_dev, stale = dev_nll, 0
            save_checkpoint(best, model=model.state_dict(), gaussian=False, epoch=epoch + 1, dev_nll=dev_nll,
                  cfg=cfg["model"], provenance=_provenance(cfg))
        else:
            stale += 1
        save_checkpoint(last, model=model.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(),
              epoch=epoch + 1, best_dev=best_dev, stale=stale)
        log.write(event="epoch", epoch=epoch + 1, train_nll=train_nll, dev_nll=dev_nll,
                  best_dev_nll=best_dev, lr=sched.get_last_lr()[0], wall_s=round(time.time() - t0, 1))
        if stale >= hp["patience"]:
            log.write(event="early_stop", epoch=epoch + 1)
            break
    write_json(done, {"best_dev_nll": best_dev, "wall_s": round(time.time() - t0, 1), "finished": utc_now()})
    return best


def fit_mixed(cfg: dict, model: InternalFlow, train: torch.Tensor, energy: OpenMMEnergy, name: str = "mixed",
              nll_weight: float | None = None) -> Path:
    """NLL on reference data plus reverse KL E_z[u(T(z)) + log q(T(z))]; energies are soft-capped for the gradient only."""
    hp, out = cfg["train"]["mixed"], output_dir(cfg, name)
    nll_weight = hp.get("nll_weight", 1.0) if nll_weight is None else nll_weight
    log = JsonLog(out / "log.jsonl")
    final, done = out / "final.pt", out / "complete.json"
    if done.exists():
        return final
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"])
    gen = torch.Generator().manual_seed(cfg["train"]["seed"] + 1)
    t0, energy_s, skipped = time.time(), 0.0, 0
    for it in range(hp["iterations"]):
        rec = mixed_step(model, opt, train, energy, gen, batch_size=hp["batch_size"], kl_weight=hp["kl_weight"],
                         nll_weight=nll_weight, energy_cap=hp["energy_cap"])
        energy_s += rec["energy_s"]
        skipped += rec["skipped"]
        if (it + 1) % hp["log_every"] == 0:
            log.write(event="iteration", iteration=it + 1, skipped_steps=skipped, nll=rec["nll"], kl=rec["kl"],
                      mean_u=rec["mean_u"], valid_fraction=rec["valid_fraction"],
                      wall_s=round(time.time() - t0, 1), energy_s=round(energy_s, 1))
    save_checkpoint(final, model=model.state_dict(), gaussian=False, epoch=hp["iterations"], cfg=cfg["model"],
          provenance=_provenance(cfg))
    write_json(done, {"wall_s": round(time.time() - t0, 1), "energy_eval_s": round(energy_s, 1), "finished": utc_now()})
    return final
