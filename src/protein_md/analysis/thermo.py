import re
from pathlib import Path

import numpy as np

from ..gromacs.gmx import Gmx


def read_xvg(path: Path) -> tuple[list[str], np.ndarray]:
    legends, rows = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith("@ s") and "legend" in line:
            legends.append(re.search(r'legend "(.*)"', line).group(1))
        elif line and line[0] not in "#@":
            rows.append([float(v) for v in line.split()])
    return legends, np.array(rows)


def extract(gmx: Gmx, edr: Path, terms: list[str], out: Path) -> Path:
    # gmx runs with cwd = the output folder, so relative paths would be resolved a second time from there
    edr, out = Path(edr).resolve(), Path(out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    gmx.run(["energy", "-f", edr, "-o", out], cwd=out.parent, log=out.with_suffix(".log"), stdin="\n".join(terms) + "\n0\n")
    return out


def summarize(path: Path, discard_fraction: float = 0.0) -> dict:
    legends, data = read_xvg(path)
    start = int(len(data) * discard_fraction)
    return {name: {"mean": float(data[start:, i + 1].mean()), "std": float(data[start:, i + 1].std(ddof=1)),
                   "n": int(len(data) - start)} for i, name in enumerate(legends)}
