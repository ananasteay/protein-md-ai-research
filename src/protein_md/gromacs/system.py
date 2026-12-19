import hashlib
import math
import re
import shutil
import subprocess
from pathlib import Path

from .. import config
from .gmx import Gmx
from ..provenance import sha256, utc_now, write_json

HIS_MENU = {"HSD": 0, "HSE": 1, "HSP": 2}  # pdb2gmx -his prompt order for charmm27
WATER_RESNAMES = {"SOL", "HOH"}  # pdb2gmx keeps the PDB residue name HOH in the .gro of crystal waters; the topology calls them SOL
KEPT_IONS = {"CA": "CA"}  # PDB residue name -> moleculetype in charmm27.ff/ions.itp (atom type CAL)


def xyz(line: str) -> tuple[float, float, float]:
    return tuple(float(line[s : s + 8]) for s in (30, 38, 46))


def split_pdb(path: Path, chains: list[str], hetatm_rules: dict[str, str],
              shell_cutoff_a: float = 3.0) -> tuple[list[str], list[str]]:
    """Rule 'keep_coordinating' (water only) keeps crystal waters whose O lies within `shell_cutoff_a` of a kept ion;
    pdb2gmx receives them with the protein, converts them to SOL and adds hydrogens."""
    protein, ions, candidates, seen = [], [], [], set()
    for line in path.read_text().splitlines():
        record = line[:6].strip()
        if record == "ATOM" and line[21] in chains:
            protein.append(line)
        elif record == "HETATM":
            res = line[17:20].strip()
            seen.add(res)
            rule = hetatm_rules.get(res)
            if rule not in ("keep", "drop", "keep_coordinating"):
                raise ValueError(f"HETATM residue {res!r}: expected 'keep', 'drop' or 'keep_coordinating' in [system.hetatm], got {rule!r}")
            if rule == "keep_coordinating":
                if res != "HOH":
                    raise ValueError(f"HETATM residue {res!r}: 'keep_coordinating' applies to HOH only")
                candidates.append(line)
            elif rule == "keep":
                if res not in KEPT_IONS:
                    raise ValueError(f"HETATM residue {res!r} cannot be kept: no ion topology mapped")
                ions.append(line)
    unused = set(hetatm_rules) - seen
    if unused:
        raise ValueError(f"[system.hetatm] lists residues absent from the PDB: {sorted(unused)}")
    shell = [w for w in candidates if w[12:16].strip() == "O"
             and any(math.dist(xyz(w), xyz(i)) <= shell_cutoff_a for i in ions)]
    return protein + shell, ions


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


def residue_keys(protein: list[str]) -> list[tuple[str, str]]:
    """(chain:number, residue name) in file order; pdb2gmx writes residues in this order and renumbers them from 1."""
    keys = []
    for line in protein:
        key = (f"{line[21]}:{int(line[22:26])}{line[26].strip()}", line[17:20].strip())
        if not keys or keys[-1] != key:
            keys.append(key)
    return keys


def expected_disulfides(pdb: Path, chains: list[str]) -> set[frozenset[str]]:
    pairs = set()
    for line in pdb.read_text().splitlines():
        if line.startswith("SSBOND") and line[15] in chains and line[29] in chains:
            pairs.add(frozenset({f"{line[15]}:{int(line[17:21])}{line[21].strip()}", f"{line[29]}:{int(line[31:35])}{line[35].strip()}"}))
    return pairs


def first_molecule(top: Path) -> tuple[list[list[str]], list[list[str]], str]:
    """Atoms and bonds of the first [ moleculetype ] of a topology, and its text."""
    text = top.read_text().split("[ moleculetype ]")[1]
    text = text.split("[ moleculetype ]")[0].split("[ system ]")[0]
    section = lambda name: [l.split() for l in re.search(rf"\[ {name} \]\n(.*?)(?=\n\[|\Z)", text, re.S).group(1).splitlines()
                            if l.strip() and not l.lstrip().startswith(";")]
    return section("atoms"), section("bonds"), text


def check_topology(sysdir: Path, protein: list[str], states: dict[str, str], disulfides: set[frozenset[str]],
                   max_ss_nm: float = 0.26) -> dict:
    """The protein topology must carry exactly the protocol histidine tautomers and exactly the crystal disulfides:
    SM-type sulfurs in CYS2 building blocks, no thiol hydrogen on a bonded cysteine, S-S distance in the structure below `max_ss_nm`."""
    residues = residue_keys(protein)
    atoms, bonds, text = first_molecule(sysdir / "topol.top")
    order, position = [], {}
    for a in atoms:  # pdb2gmx keeps the PDB residue numbers, which repeat across chains: identify residues by order
        if not order or order[-1] != (a[2], a[3]):
            order.append((a[2], a[3]))
        position[a[0]] = len(order) - 1
    if [name[:3] for _, name in order] != [name for _, name in residues[:len(order)]] or len(order) > len(residues):
        raise RuntimeError("topology residues differ from the source PDB residues in name or order")
    key = lambda atom_nr: residues[position[atom_nr]][0]
    rtp = re.findall(r"^; residue\s+\d+ (\w+) rtp (\w+)", text, re.M)
    found = {residues[i][0]: t for i, (name, t) in enumerate(rtp) if name.startswith("HIS")}
    if found != states:
        raise RuntimeError(f"histidine states in topology {found} differ from protocol {states}")
    sulfur = {a[0]: a for a in atoms if a[4] == "SG"}
    bonded = {frozenset(key(i) for i in b[:2]) for b in bonds if b[0] in sulfur and b[1] in sulfur}
    if bonded != disulfides:
        raise RuntimeError(f"disulfides in topology {sorted(map(sorted, bonded))} differ from the source PDB SSBOND records "
                           f"{sorted(map(sorted, disulfides))}")
    paired = {k for pair in bonded for k in pair}
    thiols = {key(a[0]) for a in atoms if a[4].startswith("HG") and a[3].startswith("CYS")}
    for a in sulfur.values():
        bonded_here = key(a[0]) in paired
        if (a[1] == "SM") != bonded_here or (rtp[position[a[0]]][1] == "CYS2") != bonded_here:
            raise RuntimeError(f"cysteine {key(a[0])}: sulfur type {a[1]}, rtp {rtp[position[a[0]]][1]}, bonded {bonded_here}")
    if thiols & paired:
        raise RuntimeError(f"disulfide cysteines {sorted(thiols & paired)} still carry a thiol hydrogen")
    gro = read_gro(sysdir / "processed.gro")
    coords = {key(a[0]): gro[int(a[0]) - 1][3] for a in sulfur.values()}
    lengths = {"-".join(sorted(p)): math.dist(*(coords[k] for k in p)) for p in bonded}
    if max(lengths.values(), default=0) > max_ss_nm:
        raise RuntimeError(f"S-S distances in the structure exceed {max_ss_nm} nm: {lengths}")
    return {"histidine": found, "disulfides": sorted(lengths), "free_cysteines": sorted(thiols),
            "ss_distance_nm": {k: round(v, 3) for k, v in lengths.items()}}


def check_charge(sysdir: Path, gmx: Gmx, formal: dict[str, int]) -> dict:
    """Net charge per molecule type of the preprocessed topology weighted by [ molecules ]: the system must be neutral
    and each listed ion type must carry its formal charge."""
    gmx.run(["grompp", "-f", config.path("configs/factor_xa/mdp/ions.mdp"), "-c", "solv_ions.gro", "-p", "topol.top",
             "-o", "final.tpr", "-pp", "processed.top", "-maxwarn", "0"], sysdir, sysdir / "prepare.log")
    charge = {}
    for block in (sysdir / "processed.top").read_text().split("[ moleculetype ]")[1:]:
        lines = [l.split() for l in block.splitlines() if l.strip() and not l.lstrip().startswith(";")]
        atoms = re.search(r"\[ atoms \]\n(.*?)(?=\n\[|\Z)", block, re.S).group(1).splitlines()
        charge[lines[0][0]] = sum(float(l.split()[6]) for l in atoms if l.strip() and not l.lstrip().startswith(";"))
    counts = molecule_counts(sysdir / "topol.top")
    per_type = {m: charge[m] * n for m, n in counts.items()}
    if abs(sum(per_type.values())) > 1e-3:
        raise RuntimeError(f"system net charge {sum(per_type.values()):+.4f}")
    wrong = {m: round(charge[m], 3) for m, q in formal.items() if abs(charge[m] - q) > 1e-3}
    if wrong:
        raise RuntimeError(f"ion charges differ from the formal charges {formal}: {wrong}")
    return {"net": round(sum(per_type.values()), 6), "per_type": {m: round(q, 3) for m, q in per_type.items()}}


def check_calcium(sysdir: Path, source: Path, residues: list[tuple[str, str]], max_nm: float = 0.26) -> dict:
    """Every protein ligand listed in the source LINK records of a kept Ca2+ must be within `max_nm` of it in the built system."""
    rows = (sysdir / "solv_ions.gro").read_text().splitlines()[2:-1]
    index, ids = -1, []
    for i, row in enumerate(rows):
        if i == 0 or row[:10] != rows[i - 1][:10]:
            index += 1
        ids.append(index)
    pos = lambda row: tuple(float(row[s : s + 8]) for s in (20, 28, 36))
    ion = next(pos(r) for r in rows if r[5:10].strip() == "CA" and r[10:15].strip() == "CA")
    out = {}
    for line in source.read_text().splitlines():
        if line.startswith("LINK") and line[12:16].strip() == "CA" and line[47:50] != "HOH":
            key = f"{line[51]}:{int(line[52:56])}"
            res = next(i for i, (k, _) in enumerate(residues) if k == key)
            name = line[42:46].strip()
            out[f"{key}:{name}"] = round(next(math.dist(pos(r), ion) for r, i in zip(rows, ids) if i == res and r[10:15].strip() == name), 3)
    if not out or max(out.values()) > max_nm:
        raise RuntimeError(f"Ca2+ ligand distances {out}: expected every protein ligand within {max_nm} nm")
    return out


def append_ions(sysdir: Path, ions: list[str]) -> None:
    """Insert kept ions after the protein and before any retained crystal water, so the solvent stays contiguous for genion."""
    gro = sysdir / "processed.gro"
    lines = gro.read_text().splitlines()
    box, atoms = lines[-1], lines[2:-1]
    at = next((i for i, a in enumerate(atoms) if a[5:10].strip() in WATER_RESNAMES), len(atoms))
    res_nr = int(atoms[at - 1][:5])
    new = []
    for i, pdb_line in enumerate(ions, 1):
        res = pdb_line[17:20].strip()
        x, y, z = (c / 10 for c in xyz(pdb_line))
        new.append(f"{(res_nr + i) % 100000:5d}{res:<5}{res:>5}{0:5d}{x:8.3f}{y:8.3f}{z:8.3f}")
    atoms = [*atoms[:at], *new, *atoms[at:]]
    atoms = [f"{a[:15]}{(n % 100000):5d}{a[20:]}" for n, a in enumerate(atoms, 1)]
    gro.write_text("\n".join([lines[0], f"{len(atoms):5d}", *atoms, box]) + "\n")
    top = sysdir / "topol.top"
    entries = [f"{KEPT_IONS[pdb_line[17:20].strip()]:<18}1\n" for pdb_line in ions]
    text = top.read_text()
    head, mols = text.split("[ molecules ]")
    rows = mols.splitlines(keepends=True)
    if rows and not rows[-1].endswith("\n"):
        rows[-1] += "\n"
    solvent = next((i for i, r in enumerate(rows) if r.split(";")[0].split()[:1] == ["SOL"]), len(rows))
    top.write_text(head + "[ molecules ]" + "".join(rows[:solvent] + entries + rows[solvent:]))


def topology_dependencies(sysdir: Path, gmx: Gmx) -> dict[str, str]:
    """SHA-256 of every file reached through #include from topol.top, force-field files included."""
    found, todo = {}, [sysdir / "topol.top"]
    while todo:
        path = todo.pop()
        for name in re.findall(r'^\s*#include\s+"([^"]+)"', path.read_text(), re.M):
            src = next(d / name for d in (path.parent, sysdir, gmx.top_dir()) if (d / name).exists())
            key = f"{src.parent.name}/{src.name}"
            if key not in found:
                found[key] = sha256(src)
                todo.append(src)
    return found


def check_compiled(tpr: Path, gmx: Gmx, protein: list[str], disulfides: set[frozenset[str]], force_field: str) -> dict:
    """The compiled run input must bond exactly the crystal disulfides: every cysteine sulfur is SM-type with a CB and one
    sulfur neighbour as its only bonds, and the S-S bond parameters equal the CHARMM27 SM-SM entry."""
    dump = subprocess.run([gmx.exe, "dump", "-s", tpr], capture_output=True, text=True, check=True).stdout
    block = dump.split("moltype (0):")[1].split("moltype (1):")[0]
    names = {int(i): n for i, n in re.findall(r'atom\[\s*(\d+)\]=\{name="(\w+)"\}', block)}
    types = {int(i): n for i, n in re.findall(r'type\[\s*(\d+)\]=\{name="(\w+)"', block)}
    resind = {int(i): int(r) for i, r in re.findall(r"atom\[\s*(\d+)\]=\{type=.*?resind=\s*(\d+)", block)}
    params = {int(i): (float(b), float(k)) for i, b, k in re.findall(r"functype\[(\d+)\]=BONDS, b0A=\s*(\S+), cbA=\s*(\S+),", dump)}
    bonds = [(int(t), int(a), int(b)) for t, a, b in re.findall(r"\d+ type=(\d+) \(BONDS\)\s+(\d+)\s+(\d+)", block.split("Bond:")[1].split("G96Bond:")[0])]
    sulfurs = {i for i, n in names.items() if n == "SG"}
    neighbours = {i: [] for i in sulfurs}
    for _, a, b in bonds:
        for x, y in ((a, b), (b, a)):
            if x in sulfurs:
                neighbours[x].append(y)
    keys = [k for k, _ in residue_keys(protein)]
    ss = [(t, a, b) for t, a, b in bonds if a in sulfurs and b in sulfurs]
    pairs = {frozenset({keys[resind[a]], keys[resind[b]]}) for _, a, b in ss}
    wrong = [i for i in sulfurs if types[i] != "SM" or sorted(names[j] for j in neighbours[i]) != ["CB", "SG"]]
    if pairs != disulfides or len(ss) != len(disulfides) or wrong:
        raise RuntimeError(f"compiled disulfides {sorted(map(sorted, pairs))} differ from the crystal {sorted(map(sorted, disulfides))}; "
                           f"sulfurs with a wrong type or neighbours: {sorted(wrong)}")
    ffbonded = gmx.top_dir() / f"{force_field}.ff/ffbonded.itp"
    row = next(l.split() for l in ffbonded.read_text().splitlines() if l.split()[:2] == ["SM", "SM"])
    want = (float(row[3]), float(row[4]))
    got = {params[t] for t, _, _ in ss}
    if not all(math.isclose(g, w, rel_tol=1e-5) for pair in got for g, w in zip(pair, want)):
        raise RuntimeError(f"compiled S-S bond parameters {sorted(got)} differ from the force field {want}")
    return {"disulfide_bonds": len(ss), "sulfur_atoms": len(sulfurs), "b0_nm": want[0], "kb_kj_mol_nm2": want[1]}


def topology_fingerprint(top: Path) -> str:
    """Hash of the topology without comment lines: pdb2gmx stamps user, host and date into them."""
    body = "\n".join(l for l in top.read_text().splitlines() if not l.lstrip().startswith(";"))
    return hashlib.sha256(body.encode()).hexdigest()


def molecule_counts(top: Path) -> dict[str, int]:
    block = top.read_text().split("[ molecules ]")[1]
    counts = {}
    for line in block.splitlines():
        parts = line.split(";")[0].split()
        if len(parts) == 2:
            counts[parts[0]] = counts.get(parts[0], 0) + int(parts[1])  # genion/solvate may add a second line for one molecule type
    return counts


def read_gro(path: Path) -> list[tuple[str, str, int, tuple[float, float, float]]]:
    lines = path.read_text().splitlines()
    return [(a[5:10].strip(), a[10:15].strip(), int(a[15:20]), tuple(float(a[s : s + 8]) for s in (20, 28, 36)))
            for a in lines[2:-1]]


def ion_shell_waters(gro: Path, ion_resname: str = "CA", cutoff_nm: float = 0.30) -> list[float]:
    """Distances (nm, no periodic image) from each kept ion to every water oxygen inside `cutoff_nm`; a static t=0 reading."""
    atoms = read_gro(gro)
    ions = [c for res, name, _, c in atoms if res == ion_resname and name == ion_resname]
    waters = [c for res, name, _, c in atoms if res in WATER_RESNAMES and name == "OW"]
    return sorted(round(math.dist(i, w), 3) for i in ions for w in waters if math.dist(i, w) <= cutoff_nm)


def verify_retained_waters(sysdir: Path, expected: int, ion_resname: str, cutoff_nm: float, min_oo_nm: float = 0.15) -> dict:
    """Retained crystal waters must be intact TIP3P molecules in the ion shell, counted once in the topology, and not duplicated."""
    atoms = read_gro(sysdir / "solv_ions.gro")
    ion = next(c for res, name, _, c in atoms if res == ion_resname and name == ion_resname)
    solvent = [(i, a) for i, a in enumerate(atoms) if a[0] in WATER_RESNAMES]
    if len(solvent) % 3 or any(solvent[k + j][1][1] != n for k in range(0, len(solvent), 3) for j, n in enumerate(("OW", "HW1", "HW2"))):
        raise RuntimeError("water atoms are not in OW, HW1, HW2 triplets")
    oxygens = [a[3] for _, a in solvent[::3]]
    in_shell = [o for o in oxygens if math.dist(o, ion) <= cutoff_nm]
    if len(in_shell) != expected:
        raise RuntimeError(f"expected {expected} water(s) in the ion shell, found {len(in_shell)}")
    if len(set(oxygens)) != len(oxygens):
        raise RuntimeError("two water oxygens share identical coordinates: duplicated water")
    nearest = min(math.dist(o, p) for o in in_shell for p in oxygens if p is not o) if len(oxygens) > 1 else None
    if nearest is not None and nearest < min_oo_nm:
        raise RuntimeError(f"shell water has another oxygen {nearest:.3f} nm away: duplicated or overlapping water")
    topology_waters = molecule_counts(sysdir / "topol.top").get("SOL", 0)
    if topology_waters != len(oxygens):
        raise RuntimeError(f"topology lists {topology_waters} SOL molecules but the structure has {len(oxygens)}")
    return {"waters_total": len(oxygens), "waters_in_shell": len(in_shell), "nearest_other_oxygen_nm": nearest}


def parse_ndx(path: Path) -> dict[str, list[int]]:
    groups, name = {}, None
    for line in path.read_text().splitlines():
        if line.startswith("["):
            name = line.strip("[] \n")
            groups[name] = []
        elif name:
            groups[name] += [int(x) for x in line.split()]
    return groups


def check_thermostat_groups(sysdir: Path, gmx: Gmx, groups: tuple[str, ...], ion_resnames: set[str]) -> dict:
    """The coupling groups must exist in the default index, partition the system, and put every kept ion in the solvent group."""
    log = sysdir / "prepare.log"
    gmx.run(["make_ndx", "-f", "solv_ions.gro", "-o", "index.ndx"], sysdir, log, stdin="q\n")
    ndx = {name.lower(): atoms for name, atoms in parse_ndx(sysdir / "index.ndx").items()}  # GROMACS matches names case-insensitively
    original, groups = groups, tuple(g.lower() for g in groups)
    missing = [g for g in groups if g not in ndx]
    if missing:
        raise RuntimeError(f"index groups {missing} not found in {sysdir / 'index.ndx'}")
    members = [set(ndx[g]) for g in groups]
    total = int((sysdir / "solv_ions.gro").read_text().splitlines()[1])
    if set.union(*members) != set(range(1, total + 1)) or sum(len(m) for m in members) != total:
        raise RuntimeError(f"groups {list(groups)} do not partition the {total} atoms of the system")
    ion_atoms = {n for res, _, n, _ in read_gro(sysdir / "solv_ions.gro") if res in ion_resnames}
    solvent = set(ndx.get("non-protein", []))
    if not ion_atoms <= solvent:
        raise RuntimeError(f"kept ions {sorted(ion_atoms)} are not in the Non-Protein thermostat group")
    return {"sizes": {orig: len(ndx[g]) for orig, g in zip(original, groups)}, "kept_ion_atoms": sorted(ion_atoms),
            "index_sha256": sha256(sysdir / "index.ndx")}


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
    protein, ions = split_pdb(src, sc["chains"], sc["hetatm"], sc.get("ion_shell_cutoff_a", 3.0))
    stdin = histidine_stdin(protein, sc["histidine"])
    (sysdir / "protein.pdb").write_text("\n".join(protein) + "\nTER\nEND\n")

    shutil.copy(config.path(sc["specbond"]), sysdir / "specbond.dat")
    gmx.run(["pdb2gmx", "-f", "protein.pdb", "-o", "processed.gro", "-p", "topol.top", "-ff", sc["force_field"],
             "-water", sc["water_model"], "-his", "-merge", "all"], sysdir, log, stdin=stdin)
    disulfides = expected_disulfides(src, sc["chains"])
    topology = check_topology(sysdir, protein, sc["histidine"], disulfides)
    append_ions(sysdir, ions)

    gmx.run(["editconf", "-f", "processed.gro", "-o", "newbox.gro", "-c",
             "-d", sc["box_distance_nm"], "-bt", sc["box_type"]], sysdir, log)
    gmx.run(["solvate", "-cp", "newbox.gro", "-cs", sc["water_box"], "-o", "solv.gro", "-p", "topol.top"], sysdir, log)
    gmx.run(["grompp", "-f", config.path("configs/factor_xa/mdp/ions.mdp"), "-c", "solv.gro",
             "-p", "topol.top", "-o", "ions.tpr", "-maxwarn", "0"], sysdir, log)
    gmx.run(["genion", "-s", "ions.tpr", "-o", "solv_ions.gro", "-p", "topol.top",
             "-pname", "NA", "-nname", "CL", "-conc", sc["salt_molar"], "-neutral",
             "-seed", sc["genion_seed"]], sysdir, log, stdin="SOL\n")

    shell_cutoff_nm = sc.get("ion_shell_cutoff_a", 3.0) / 10
    shell = ion_shell_waters(sysdir / "solv_ions.gro", cutoff_nm=shell_cutoff_nm)
    kept_waters = sum(1 for l in protein if l[17:20] == "HOH" and l.startswith("HETATM"))
    if kept_waters and len(shell) < kept_waters:
        raise RuntimeError(f"{kept_waters} crystal water(s) kept for the ion shell but only {len(shell)} remain within "
                           f"{shell_cutoff_nm} nm after genion; change [system].genion_seed")
    water_check = verify_retained_waters(sysdir, kept_waters, "CA", shell_cutoff_nm) if kept_waters else None
    charge = check_charge(sysdir, gmx, {"CA": 2})
    calcium = check_calcium(sysdir, src, residue_keys(protein))
    compiled = check_compiled(sysdir / "final.tpr", gmx, protein, disulfides, sc["force_field"])
    thermostat = check_thermostat_groups(sysdir, gmx, tuple(cfg["system"]["thermostat_groups"]),
                                         {i[17:20].strip() for i in ions})

    gro_lines = (sysdir / "solv_ions.gro").read_text().splitlines()
    write_json(sysdir / "system.json", {
        "built": utc_now(),
        "gmx": gmx.version(),
        "source_pdb": {"path": sc["source_pdb"], "sha256": sha256(src)},
        "kept_ions": sorted({line[17:20].strip() for line in ions}),
        "genion_seed": sc["genion_seed"],
        "topology_fingerprint": topology_fingerprint(sysdir / "topol.top"),
        "topology_dependencies": topology_dependencies(sysdir, gmx),
        "compiled_topology": compiled,
        "ion_shell_waters_at_t0_nm": shell,
        "crystal_waters_retained": kept_waters,
        "retained_water_check": water_check,
        "thermostat_groups": thermostat,
        "topology_checks": topology,
        "charge": charge,
        "calcium_ligand_distances_nm": calcium,
        "atoms": int(gro_lines[1]),
        "box": gro_lines[-1].split(),
        "molecules": molecule_counts(sysdir / "topol.top"),
        "files": {p.name: sha256(p) for p in sorted(sysdir.glob("*.gro")) + [sysdir / "topol.top"]},
    })
    return sysdir
