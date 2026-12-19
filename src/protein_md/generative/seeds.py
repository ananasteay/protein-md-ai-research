"""Training-seed variance of the maximum-likelihood RealNVP: independent model initialisations and mini-batch
orders, evaluated at the same set of evaluation (sampling) seeds. Separates two sources of ESS variation that the
single-model evaluation cannot: the evaluation draw and the trained network."""
import copy
import json
from pathlib import Path

import numpy as np

from .. import config
from ..provenance import utc_now, write_json
from . import data, evaluate, train
from .energy import OpenMMEnergy


def run(cfg: dict, training_seeds: list[int], eval_seeds: list[int], n_samples: int | None = None) -> dict:
    zmat, topology = data.zmatrix_for(cfg)
    sets = {k: data.load_split(cfg, k) for k in ("train", "dev")}
    internal = {k: data.internal_of(d.xyz, zmat) for k, d in sets.items()}
    energy = OpenMMEnergy(cfg)
    ev = cfg["evaluate"]
    n = n_samples or ev["n_samples"]
    root = config.path(cfg["train"]["output_dir"]).parent / "seeds"
    records = []
    for s in training_seeds:
        c = copy.deepcopy(cfg)
        c["model"]["seed"] = s
        c["train"]["seed"] = s
        c["train"]["output_dir"] = str((root / f"train_seed_{s}").relative_to(config.ROOT))
        model = train.build_model(c, zmat, internal["train"])
        best = train.fit_nll(c, model, internal["train"], internal["dev"])
        model = train.load_model(c, best)
        row = {"training_seed": s, "dev_nll": train.nll(model, internal["dev"]), "ess_by_eval_seed": {}}
        for es in eval_seeds:
            smp = evaluate.draw_samples(model, energy, n, ev["batch_size"], es)
            from . import reweighting as rw
            ok = smp.valid & np.isfinite(smp.log_w)
            row["ess_by_eval_seed"][str(es)] = rw.effective_sample_size(smp.log_w[ok]) if ok.any() else 0.0
        records.append(row)
        print(json.dumps(row), flush=True)
    out = {"generated": utc_now(), "n_samples": n, "eval_seeds": eval_seeds, "records": records,
           "note": "maximum-likelihood RealNVP only; mixed-objective models are not retrained"}
    write_json(root / "summary.json", out)
    return out
