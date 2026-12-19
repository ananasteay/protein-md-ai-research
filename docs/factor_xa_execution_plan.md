# Factor Xa: configuration and native execution plan

Status: superseded. The protocol was approved on 2026-12-17 and executed (`results/factor_xa/`, a reduced system without disulfide bonds). The corrected system uses `configs/factor_xa/protocol_v2.toml`; see `docs/factor_xa_topology_correction.md` and `docs/factor_xa_runpod_provenance.md`. This file keeps the decisions and the native command sequence of the first run.

Scientific reasoning, evidence and limitations are in `docs/factor_xa_preparation.md`. Linux validation does not substitute for native runs.

## Decisions

| # | Decision | State |
|---|---|---|
| 1 | Force field, water, apo, Ca2+ kept, 0.15 M salt | agreed |
| 2 | His A145 | **HSD**, applied (geometry and PROPKA agree) |
| 3 | His A57 (HSD vs HSP), A91 (HSE vs HSD), A83/A199/L101 HSE | A57 HSD, A91 HSE kept; both uncertain, documented; sensitivity run optional |
| 4 | Thermostat groups | **Protein / Non-Protein** applied in nvt, npt, md; validated by `validate-mdp`, `check-groups` and real `grompp` |
| 5 | Crystal waters | **`HOH = "keep_coordinating"`** (decided): HOH A612 kept, 162 others dropped; verified as one TIP3P molecule, preserved through solvation and genion, not duplicated |
| 6 | Sodium | accepted limitation: 1FJS has no crystallographic Na+; the system contains 36 genion Na+ (bulk), and Na+-site occupancy is uncontrolled and not guaranteed. Not "Na+-free", not Na+-bound |
| 7 | Replicas | three, implemented: seeds in `[replicas]`, per-replica directories, recorded seeds and metadata, `--replica N` |
| 8 | Production length | configurable per run: `--length-ns`; decide after the native benchmark |

On item 5: the default build is now the retained-water build (39,596 atoms; SOL 11,702 including the crystal water). `HOH = "drop"` still works and starts five-coordinate. Changing it after replicas exist needs new replica directories; the code refuses to reuse the old ones.

## Native commands (macOS, `md-research`)

Run from the repository root. Stop at the first failure. Nothing before step C runs dynamics.

```bash
conda activate md-research

# A. checks, no simulation
python -m protein_md env
python -m protein_md verify-inputs                 # inputs match manifest (approval flag is excluded from the digest)
python -m protein_md validate-mdp                  # mdp parameters consistent
python -m unittest discover -s tests               # report the counts; GROMACS tests run natively

# B. build and inspect the system
python -m protein_md prepare --force
python -m protein_md check-groups
python - <<'PY'
import json
d = json.load(open("results/factor_xa/system/system.json"))
print(d["atoms"], d["molecules"], d["genion_seed"], d["ion_shell_waters_at_t0_nm"], d["retained_water_check"], d["thermostat_groups"]["sizes"])
PY
# Linux reference: 39596 atoms; CA 1, NA 36, CL 36, SOL 11702; crystal_waters_retained 1; shell water at 0.183 nm; Protein 4417 / Non-Protein 35179.
# A different atom or ion count natively is a finding to report, not to ignore.

# C. only after review, with approved = true in [system]
python -m protein_md run em --ntomp 4              # shared by all replicas
python -m protein_md benchmark --stage nvt --nsteps 5000     # picks ntomp; see experiments/factor_xa/benchmarks/

# D. first diagnostic simulation = replica 1
LEN=5                                              # production ns for the diagnostic; set from the measured ns/day: hours = LEN / ns_per_day * 24
python -m protein_md run nvt --replica 1
python -m protein_md analyze thermo results/factor_xa/replicas/r01/nvt/nvt.edr --terms Temperature Potential
python -m protein_md run npt --replica 1
python -m protein_md analyze thermo results/factor_xa/replicas/r01/npt/npt.edr --terms Temperature Pressure Density
python -m protein_md run md --replica 1 --length-ns $LEN
python -m protein_md analyze ca-site --replica 1   # writes results/factor_xa/analysis/r01/ca_site.json
python -m protein_md analyze run --replica 1
python -m protein_md analyze thermo results/factor_xa/replicas/r01/md/md.edr --terms Potential Temperature Pressure Density
python -m protein_md status

# E. subsequent replicas, once replica 1 passes the checks below (same LEN)
for r in 2 3; do
  python -m protein_md run nvt --replica $r && python -m protein_md run npt --replica $r \
    && python -m protein_md run md --replica $r --length-ns $LEN \
    && python -m protein_md analyze ca-site --replica $r && python -m protein_md analyze run --replica $r
done
```

Interrupted runs resume by repeating the same command (include the same `--length-ns` for `md`). Changed inputs refuse to resume; `--restart` archives the stage as `<stage>.attempt-<timestamp>` and never deletes it.
Each run writes a record to `experiments/factor_xa/runs/`; seeds are in `replica.json` and every record.

## Checks between steps

- `run em` exits 0 (converged to Fmax < 1000); `check-groups` and `prepare` passed.
- NVT: both thermostat groups near 300 K; NPT: density and box volume plateau; production: temperature, pressure and potential energy stationary after the discarded start.
- Ca2+ (`ca_site.json`): `any_ligand_lost` false; coordination number starts at 6 and the shell water and its exchange are stable; report any loss of the retained water or a persistent drop to 5.
- Protein backbone RMSD plateau; no unexpected GROMACS warnings (`-maxwarn 0` is enforced).
- Before reading replica differences: the three replicas must show different trajectories (different seeds are recorded, but divergence has not been tested yet).

## Approval checklist

- [ ] Retained shell water (5) and the sodium wording (6)
- [ ] Histidine table (decisions 2, 3)
- [ ] Thermostat groups and MDP audit (4); `validate-mdp` and `check-groups` clean natively
- [ ] Native unit-test run
- [ ] Replica seeds and layout (7)
- [ ] `approved = true`
