# Factor Xa topology correction (v1 → v2)

## Finding
The first production run (`configs/factor_xa/protocol.toml`, results in `results/factor_xa/`) used a topology with **none of the eight crystallographic disulfide bonds**. All 16 cysteines were thiols (each carried an `HG` hydrogen, rtp `CYS`, sulfur type `S`). In the trajectories the Sγ–Sγ distances of the eight 1FJS pairs were 3.65–5.55 Å (crystal: 2.29–2.45 Å). Those results are kept unchanged and are labelled the **reduced, disulfide-free system**; they are not used for conclusions about Factor Xa.

## Root cause
- `pdb2gmx` links S–S pairs automatically only when the Sγ–Sγ distance is within about 10% of the 0.2 nm in GROMACS's `specbond.dat`. The 1FJS pairs are 0.229–0.245 nm apart, so none was linked. The prepare log printed the distances but linked nothing.
- The pipeline ran `pdb2gmx` without `-merge`, so heavy chain A and light chain L were separate molecule types. The interchain bond Cys122(A)–Cys132(L) cannot be created across molecule types at all.
- Tested in GROMACS 2025.4 on the 1FJS input: default `specbond.dat` → 0 links; `-ss` alone → 0 links; `specbond.dat` with 0.24 nm, chains separate → 7 links (not the interchain one); `specbond.dat` with 0.24 nm and `-merge all` → **8 links**. So `-ss` alone does not fix it; both a project `specbond.dat` and merged chains are required.

## Fix (protocol_v2)
- `configs/factor_xa/specbond.dat` (CYS SG–SG, 0.24 nm, CYS2), copied into the system directory; `pdb2gmx -merge all`.
- `prepare` now fails unless all checks pass and records them in `system.json`:
  - bonded Sγ–Sγ pairs equal the SSBOND records of the input PDB (chain and residue, one-to-one), each pair ≤ 0.26 nm in the structure;
  - bonded cysteines are rtp `CYS2` with sulfur type `SM` and no `HG`; every other cysteine is a free thiol (none expected);
  - histidine rtp states equal the protocol's;
  - `grompp` net charge is 0, Ca²⁺ carries +2;
  - all five protein Ca²⁺ ligands within 0.26 nm; one retained water.
- `run_stage` refuses to start a stage (fresh or restarted) unless `system.json` carries these checks and the stored hash of `topol.top` still matches. The v1 system has no such record, so no new v1 stage can run. v1 can no longer be rebuilt with the v2 code (intended).
- Tests: unit tests for SSBOND parsing and `check_topology` (missing bond, thiol building block, stretched pair, accepted case); a real-GROMACS test that the v2 build has 8 S–S bonds, no free cysteines, charge 0 and the five calcium ligands, and that the stock `specbond.dat` is rejected; gate tests for missing checks and an edited topology.
- Provenance: v2 writes to `results/factor_xa_v2/` and `experiments/factor_xa_v2/`; `results/factor_xa/` and `experiments/factor_xa/` are untouched.

## v2 system, verified before any production
| Item | v1 | v2 |
|---|---|---|
| Disulfides bonded | 0 of 8 | 8 of 8 (A22–A27, A42–A58, A122–L132, A168–A182, A191–A220, L89–L100, L96–L109, L111–L124) |
| Structure S–S, nm | 0.229–0.245 (unbonded) | 0.228–0.245; after EM 0.201–0.204 |
| Atoms | 39,596 | 39,577 (−16 HG, one fewer water) |
| Charge | 0 | 0 (protein −2, Ca²⁺ +2, 36 Na⁺, 36 Cl⁻) |
| Ca²⁺ ligand distances, nm | — | Asp70 OD2 0.230, Asn72 O 0.216, Gln75 O 0.244, Glu77 OE2 0.227, Glu80 OE2 0.238 |
| Histidines | HSD 57, 145; HSE 83, 91, 199, L101 | same |
| EM (Linux check) | converged | converged, 856 steps |

## Other preparation risks reviewed
- **Apo model from a holo structure.** Z34, glycerol and chloride are removed by design; the pocket geometry is ligand-induced. Pocket results describe the relaxation of that geometry, not an apo ensemble.
- **Histidine states set by hand** (no PROPKA step); His91 is the one position where the choice is not clear-cut. Not changed, to keep v2 comparable with v1.
- **Short restraint equilibration.** NVT and NPT are 100 ps each with position restraints; in v1 the production density settled about 4 kg/m³ above the NPT end. Unchanged for comparability; a longer NPT is recommended before any future production run.
- **Retained water** at 1.83 Å from Ca²⁺ in the crystal is kept (one TIP3P molecule); checked.
- **Partial occupancy.** 20 atoms in 1FJS have occupancy ≠ 1 and no altlocs; the stored coordinates are used as given.
- **Ion placement** is random (`genion_seed` fixed); Na⁺ and Cl⁻ are not near the 220-loop in v1 and the seed is unchanged.
- **Termini** of both fragments are zwitterionic, which differs from a full-length protein.
- **Residue numbering** repeats across chains in the topology; checks identify residues by order and chain.

## Seeds and protocol
The three replicas keep the same `gen_seed` (731905, 262144, 918273) and the derived `ld_seed` values of the first run; MDPs, 10 ns length, thermostat groups and flags are identical. Production is not bit-reproducible with `-update gpu`. Replica 1's NVT and NPT also run on the GPU this time (in v1 they ran on the Mac).

## Runtime and cost
Measured values for the v2 run (throughput, cost, pod, transfer) are in `docs/factor_xa_runpod_provenance.md`.

## Bundle
`results/_migration/fx2-migration-bundle.tar.gz` (checksum in the adjacent `.sha256`) holds the code, the validated system, protocol_v2 with `approved = false`, the manifest and the `MIGRATION/` scripts; the first bundle is untouched. Steps are in `MIGRATION/README_MIGRATION.md`.
