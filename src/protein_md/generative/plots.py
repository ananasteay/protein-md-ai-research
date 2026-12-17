"""Axis-level plotting primitives; figures are built with `Figure`, so they render inline and write PNGs headlessly."""
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from . import stats

TICKS = [-180, -90, 0, 90, 180]


def fes(ax, angles, weights, bins, title, vmax=8.0):
    """Free-energy surface F/kT = -log p(phi, psi) from (optionally weighted) backbone angles in radians."""
    f, _ = stats.circular_free_energy(angles, weights, bins)
    f = np.where(np.isfinite(f), f, np.nan)
    im = ax.imshow(np.clip(f.T, 0, vmax), origin="lower", extent=[-180, 180, -180, 180], vmin=0, vmax=vmax, cmap="viridis")
    ax.set(title=title, xlabel=r"$\phi$ (deg)", ylabel=r"$\psi$ (deg)", xticks=TICKS, yticks=TICKS)
    return im


def energy_hist(ax, series: dict[str, tuple[np.ndarray, np.ndarray | None]], nbins: int = 80):
    allv = np.concatenate([v for v, _ in series.values()])
    bins = np.linspace(*np.percentile(allv, [0.2, 99.8]), nbins)
    for name, (values, weights) in series.items():
        ax.hist(values, bins=bins, weights=weights, density=True, histtype="step", label=name)
    ax.set(xlabel="potential energy (kJ/mol)", ylabel="density")
    ax.legend(fontsize=7)


def weight_hist(ax, log_w: np.ndarray, label: str, floor: float = -40.0):
    lw = log_w[np.isfinite(log_w)]
    lw = lw - lw.max()
    ax.hist(lw, bins=np.linspace(max(lw.min(), floor), 0, 60), histtype="step", label=label)
    ax.set(xlabel="log weight - max", ylabel="count")


def cumulative_weight(ax, log_w: np.ndarray, label: str):
    lw = log_w[np.isfinite(log_w)]
    lw = lw - lw.max()
    w = np.sort(np.exp(lw) / np.exp(lw).sum())[::-1]
    ax.plot(np.arange(1, len(w) + 1), np.cumsum(w), label=label)
    ax.set(xlabel="samples ranked by weight", ylabel="cumulative weight", xscale="log")


def read_log(path: Path, event: str) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    return [r for r in rows if r.get("event") == event]


def nll_curves(ax, epochs: list[dict]):
    x = [r["epoch"] for r in epochs]
    ax.plot(x, [r["train_nll"] for r in epochs], label="train")
    ax.plot(x, [r["dev_nll"] for r in epochs], label="dev")
    ax.set(xlabel="epoch", ylabel="NLL (nats, internal-coordinate measure)", title="likelihood training")
    ax.legend()


def mixed_curves(ax, iterations: list[dict]):
    x = [r["iteration"] for r in iterations]
    ax.plot(x, [r["kl"] for r in iterations], label="reverse-KL term")
    ax.plot(x, [r["nll"] for r in iterations], label="NLL term")
    ax.set(xlabel="iteration", title="likelihood + reverse KL")
    ax.legend()


def chain_traces(ax, phi: np.ndarray, acceptance: float, n_chains: int = 6):
    for c in range(min(n_chains, phi.shape[1])):
        ax.plot(np.degrees(phi[:, c]), lw=0.7)
    ax.set(xlabel="MCMC step", ylabel=r"$\phi$ (deg)", title=f"latent-space MCMC, acceptance {acceptance:.2f}")


def ramachandran(path: Path, panels: list[tuple[str, np.ndarray, np.ndarray | None]], bins: int, subtitle: str):
    fig = Figure(figsize=(3.6 * len(panels), 3.9), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, len(panels)))
    for ax, (title, angles, weights) in zip(axes, panels):
        im = fes(ax, angles, weights, bins, title)
    fig.colorbar(im, ax=axes, label="F / kT", shrink=0.85)
    fig.suptitle(subtitle, fontsize=9)
    fig.savefig(path, dpi=160)


def energy_histograms(path: Path, series: dict[str, tuple[np.ndarray, np.ndarray | None]], subtitle: str):
    fig = Figure(figsize=(5.6, 3.8), layout="constrained")
    energy_hist(fig.subplots(), series)
    fig.suptitle(subtitle, fontsize=9)
    fig.savefig(path, dpi=160)


def weight_diagnostics(path: Path, log_weights: dict[str, np.ndarray], subtitle: str):
    fig = Figure(figsize=(9, 3.6), layout="constrained")
    axes = fig.subplots(1, 2)
    for name, lw in log_weights.items():
        weight_hist(axes[0], lw, name)
        cumulative_weight(axes[1], lw, name)
    axes[0].legend(fontsize=7)
    fig.suptitle(subtitle, fontsize=9)
    fig.savefig(path, dpi=160)


def training_curves(path: Path, nll_log: Path, mixed_log: Path | None):
    has_mixed = bool(mixed_log and mixed_log.exists())
    fig = Figure(figsize=(9, 3.4), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, 2 if has_mixed else 1))
    nll_curves(axes[0], read_log(nll_log, "epoch"))
    if has_mixed:
        mixed_curves(axes[1], read_log(mixed_log, "iteration"))
    fig.savefig(path, dpi=160)


def mcmc_traces(path: Path, phi: np.ndarray, acceptance: float, subtitle: str):
    fig = Figure(figsize=(7, 3.2), layout="constrained")
    chain_traces(fig.subplots(), phi, acceptance)
    fig.suptitle(subtitle, fontsize=8)
    fig.savefig(path, dpi=160)
