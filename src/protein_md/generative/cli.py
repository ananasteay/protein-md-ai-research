import argparse
import sys
from pathlib import Path

from .config import DEFAULT_CONFIG, load


def cmd_reference(args, cfg) -> int:
    from . import reference

    for i in args.indices or range(cfg["reference"]["n_trajectories"]):
        path = reference.run_trajectory(cfg, i, args.threads)
        print(f"trajectory {i}: {path}", flush=True)
    return 0


def cmd_train(args, cfg) -> int:
    from . import data, train
    from .energy import OpenMMEnergy

    zmat, _ = data.zmatrix_for(cfg)
    sets = {k: data.load_split(cfg, k) for k in ("train", "dev")}
    internal = {k: data.internal_of(d.xyz, zmat) for k, d in sets.items()}
    model = train.build_model(cfg, zmat, internal["train"])
    if "nll" in args.stages:
        train.fit_nll(cfg, model, internal["train"], internal["dev"])
    if "mixed" in args.stages:
        best = train.output_dir(cfg, "nll") / "best.pt"
        if not best.exists():
            raise FileNotFoundError(f"{best} missing; run the nll stage first")
        model = train.load_model(cfg, best)
        model.train()
        hp = cfg["train"]["mixed"]
        for key, value in (("kl_weight", args.kl_weight), ("nll_weight", args.nll_weight), ("iterations", args.iterations)):
            if value is not None:
                hp[key] = value
        train.fit_mixed(cfg, model, internal["train"], OpenMMEnergy(cfg), name=args.name)
    return 0


def cmd_mcmc(args, cfg) -> int:
    from . import report

    print(report.run_mcmc(cfg, args.model))
    return 0


def cmd_evaluate(args, cfg) -> int:
    from . import report

    record = report.run(cfg)
    for name, m in record["models"].items():
        print(f"{name}: ESS {m['ess']:.0f} ({m['ess_fraction_of_valid']:.3%} of valid), "
              f"JS vs pooled: unweighted {m['js_unweighted_vs_pooled']:.4f}, reweighted {m['js_reweighted_vs_pooled']:.4f}")
    return 0


def cmd_seeds(args, cfg) -> int:
    from . import seeds

    seeds.run(cfg, args.training_seeds, args.eval_seeds, args.n_samples)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="protein-md bg")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("reference", help="generate reference MD trajectories with OpenMM")
    r.add_argument("--indices", type=int, nargs="+")
    r.add_argument("--threads", type=int, default=1)
    r.set_defaults(func=cmd_reference)

    t = sub.add_parser("train", help="likelihood training, then likelihood + reverse-KL fine-tuning")
    t.add_argument("--stages", nargs="+", choices=["nll", "mixed"], default=["nll", "mixed"])
    t.add_argument("--name", default="mixed", help="output subdirectory of the likelihood + KL stage (must start with 'mixed')")
    t.add_argument("--kl-weight", type=float)
    t.add_argument("--nll-weight", type=float)
    t.add_argument("--iterations", type=int)
    t.set_defaults(func=cmd_train)

    m = sub.add_parser("mcmc", help="latent-space Metropolis sampling with a trained flow")
    m.add_argument("--model", required=True, help="name as printed by `evaluate`, e.g. realnvp_nll or realnvp_mixed")
    m.set_defaults(func=cmd_mcmc)

    sd = sub.add_parser("seeds", help="independent training seeds of the likelihood-trained flow, ESS at fixed evaluation seeds")
    sd.add_argument("--training-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    sd.add_argument("--eval-seeds", type=int, nargs="+", default=[1, 11, 21])
    sd.add_argument("--n-samples", type=int)
    sd.set_defaults(func=cmd_seeds)

    sub.add_parser("evaluate", help="sample, reweight, compare with reference MD, write figures and JSON").set_defaults(func=cmd_evaluate)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args, load(args.config))
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
