import json
from pathlib import Path

from protein_md.gromacs import system


def write_validated_system_json(sysdir: Path) -> None:
    info = {k: {} for k in ("topology_checks", "charge", "calcium_ligand_distances_nm", "compiled_topology", "topology_dependencies")}
    info["topology_fingerprint"] = system.topology_fingerprint(sysdir / "topol.top")
    (sysdir / "system.json").write_text(json.dumps(info))
