# Factor Xa system preparation

Target: PDB 1FJS, human coagulation Factor Xa, 1.92 A. The system is built by `python -m protein_md prepare` from
`experiments/factor_xa/input/1fjs.pdb` and `configs/factor_xa/`. The protocol is not approved (`[system].approved = false`),
so no production run exists.

## Legacy tutorial run (2026-02-16)

- Protein only: all HETATM removed (no Ca2+, inhibitor, Cl-, glycerol or waters); CHARMM27/TIP3P, dodecahedron 1.0 nm, 39,600 atoms.
- Energy minimisation converged (Fmax < 1000 in 850 steps). NVT was interrupted at about 24 ps of 100 ps, without a usable checkpoint. NPT and production never ran.
- Superseded: the new protocol keeps Ca2+ and restarts from minimisation. The local files remain under `references/` (untracked).

## HETATM review (1FJS, 1.92 A)

| Record | Decision | Reason |
|---|---|---|
| CA A507 | keep | Structural Ca2+ coordinated by Asp70 OD2, Asn72 O, Gln75 O, Glu77 OE2, Glu80 OE2, one water (1.83-2.45 A). |
| CL A508 | drop | 2.98 A from His83 NE2; treated as bulk ion, replaced by genion. |
| GOL x6 | drop | Cryoprotectant. |
| Z34 A500 | drop | Co-crystallised inhibitor; apo simulation. Holo/ligand-bound runs need ligand parameterisation (not done). |
| HOH x163 | drop | Re-solvated; crystal waters near Ca2+ not retained. |

Ca2+ parameters: `charmm27.ff/ions.itp` `CA` / type `CAL`, +2, sigma 0.2436 nm, eps 0.502 kJ/mol (Beglov-Roux) with NBFIX. Implementation: protein-only `pdb2gmx`, then Ca coordinates appended to the `.gro` and `CA 1` to `[ molecules ]`. Net charge protein (-2) + Ca (+2) = 0.

## Histidine protonation (open decision)

Protocol keeps the legacy states pending approval.

| Residue | Protocol | Geometry (X-ray, no H) | PROPKA/PDB2PQR pH 7 |
|---|---|---|---|
| A57 (catalytic) | HSD | HSD consistent with triad: ND1...Asp102 OD2 2.78 A | HSP, pKa ~7.1-7.2 (borderline) |
| A83 | HSE | ambiguous | HSE |
| A91 | HSE | HSE | HSD |
| A145 | HSE | HSD-like (ND1 near Thr144 O) | HSD |
| A199 | HSE | ambiguous | HSE |
| L101 | HSE | ambiguous | HSE |

Needs your decision: A57 (HSD vs HSP), A145 and A91 tautomers. Change `[system.histidine]` and rerun `prepare --force`.

## Other open decisions

- Keep Ca2+ (recommended, configured) and confirm dropping Z34 / crystal waters.
- Single `tc-grps` (inherited from tutorial mdps; protein/non-protein split is more conventional).
- Production length: 1 ns tutorial default is a diagnostic run, not sampling.

## Validation of the pipeline (Linux, GROMACS 2025.4; not native macOS)

`prepare` builds a neutral system (39,605 atoms; CA 1, NA 36, CL 36, SOL 11,705), and `grompp -maxwarn 0` followed by
minimisation converges in 846 steps (Epot -6.174e5 kJ/mol). A 300-step benchmark runs, but its ns/day is not representative.
No native benchmark, NVT, NPT or production results exist.
