import re
from pathlib import Path

from .. import config
from .gmx import Gmx
from ..provenance import sha256, utc_now, write_json

HIS_MENU = {"HSD": 0, "HSE": 1, "HSP": 2}  # pdb2gmx -his prompt order for charmm27
KEPT_IONS = {"CA": "CA"}  # PDB residue name -> moleculetype in charmm27.ff/ions.itp (atom type CAL)


def split_pdb(path: Path, chains: list[str], hetatm_rules: dict[str, str]) -> tuple[list[str], list[str]]:
    protein, ions, seen = [], [], set()
    for line in path.read_text().splitlines():
        record = line[:6].strip()
        if record == "ATOM" and line[21] in chains:
            protein.append(line)
        elif record == "HETATM":
            res = line[17:20].strip()
            seen.add(res)
            rule = hetatm_rules.get(res)
            if rule not in ("keep", "drop"):
                raise ValueError(f"HETATM residue {res!r}: expected 'keep' or 'drop' in [system.hetatm], got {rule!r}")
            if rule == "keep":
                if res not in KEPT_IONS:
                    raise ValueError(f"HETATM residue {res!r} cannot be kept: no ion topology mapped")
                ions.append(line)
    unused = set(hetatm_rules) - seen
    if unused:
        raise ValueError(f"[system.hetatm] lists residues absent from the PDB: {sorted(unused)}")
    return protein, ions


def histidine_keys(protein: list[str]) -> list[str]:
    keys = []
    for line in protein:
        if line[17:20] == "HIS":
            key = f"{line[21]}:{int(line[22:26])}"
            if key not in keys:
                keys.append(key)
    return keys


def histidine_stdin(protein: list[str], states: dict[str, str]) -> str:
    keys = histidine_keys(protein)
    if set(keys) != set(states):
        raise ValueError(f"[system.histidine] must list exactly {keys}, got {sorted(states)}")
    return "".join(f"{HIS_MENU[states[k]]}\n" for k in keys)


def check_histidines(sysdir: Path, chains: list[str], states: dict[str, str]) -> None:
    found = {}
    for chain in chains:
        itp = sysdir / f"topol_Protein_chain_{chain}.itp"
        for m in re.finditer(r"^; residue\s+(\d+) HIS\w* rtp (\w+)", itp.read_text(), re.M):
            found[f"{chain}:{m.group(1)}"] = m.group(2)
    if found != states:
        raise RuntimeError(f"histidine states in topology {found} differ from protocol {states}")


def append_ions(sysdir: Path, ions: list[str]) -> None:
    gro = sysdir / "processed.gro"
    lines = gro.read_text().splitlines()
    n_atoms, box, atoms = int(lines[1]), lines[-1], lines[2:-1]
    res_nr = int(atoms[-1][:5])
    for i, pdb_line in enumerate(ions, 1):
        res = pdb_line[17:20].strip()
        x, y, z = (float(pdb_line[s : s + 8]) / 10 for s in (30, 38, 46))  # Angstrom -> nm
        atoms.append(f"{(res_nr + i) % 100000:5d}{res:<5}{res:>5}{(n_atoms + i) % 100000:5d}{x:8.3f}{y:8.3f}{z:8.3f}")
    gro.write_text("\n".join([lines[0], f"{n_atoms + len(ions):5d}", *atoms, box]) + "\n")
    top = sysdir / "topol.top"
    with open(top, "a") as f:
        for pdb_line in ions:
            f.write(f"{KEPT_IONS[pdb_line[17:20].strip()]:<18}1\n")


def molecule_counts(top: Path) -> dict[str, int]:
    block = top.read_text().split("[ molecules ]")[1]
    counts = {}
    for line in block.splitlines():
        parts = line.split(";")[0].split()
        if len(parts) == 2:
            counts[parts[0]] = int(parts[1])
    return counts


def prepare(cfg: dict, gmx: Gmx, force: bool = False) -> Path:
    sc = cfg["system"]
    sysdir = config.path(sc["output_dir"])
    if sysdir.exists() and any(sysdir.iterdir()):
        if not force:
            raise FileExistsError(f"{sysdir} is not empty; use --force to archive it and rebuild")
        sysdir.rename(sysdir.with_name(f"{sysdir.name}.attempt-{utc_now()}"))
    sysdir.mkdir(parents=True)
    log = sysdir / "prepare.log"

    src = config.path(sc["source_pdb"])
    protein, ions = split_pdb(src, sc["chains"], sc["hetatm"])
    stdin = histidine_stdin(protein, sc["histidine"])
    (sysdir / "protein.pdb").write_text("\n".join(protein) + "\nTER\nEND\n")

    gmx.run(["pdb2gmx", "-f", "protein.pdb", "-o", "processed.gro", "-p", "topol.top",
             "-ff", sc["force_field"], "-water", sc["water_model"], "-his"], sysdir, log, stdin=stdin)
    check_histidines(sysdir, sc["chains"], sc["histidine"])
    append_ions(sysdir, ions)

    gmx.run(["editconf", "-f", "processed.gro", "-o", "newbox.gro", "-c",
             "-d", sc["box_distance_nm"], "-bt", sc["box_type"]], sysdir, log)
    gmx.run(["solvate", "-cp", "newbox.gro", "-cs", sc["water_box"], "-o", "solv.gro", "-p", "topol.top"], sysdir, log)
    gmx.run(["grompp", "-f", config.path("configs/factor_xa/mdp/ions.mdp"), "-c", "solv.gro",
             "-p", "topol.top", "-o", "ions.tpr", "-maxwarn", "0"], sysdir, log)
    gmx.run(["genion", "-s", "ions.tpr", "-o", "solv_ions.gro", "-p", "topol.top",
             "-pname", "NA", "-nname", "CL", "-conc", sc["salt_molar"], "-neutral"], sysdir, log, stdin="SOL\n")

    gro_lines = (sysdir / "solv_ions.gro").read_text().splitlines()
    write_json(sysdir / "system.json", {
        "built": utc_now(),
        "gmx": gmx.version(),
        "source_pdb": {"path": sc["source_pdb"], "sha256": sha256(src)},
        "kept_ions": sorted({line[17:20].strip() for line in ions}),
        "histidine": sc["histidine"],
        "atoms": int(gro_lines[1]),
        "box": gro_lines[-1].split(),
        "molecules": molecule_counts(sysdir / "topol.top"),
        "files": {p.name: sha256(p) for p in sorted(sysdir.glob("*.gro")) + [sysdir / "topol.top"]},
    })
    return sysdir
