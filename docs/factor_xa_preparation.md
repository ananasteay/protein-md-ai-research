# Factor Xa system preparation

Target: PDB 1FJS, human coagulation Factor Xa, 1.92 A. The system is built by `python -m protein_md prepare` from
`experiments/factor_xa/input/1fjs.pdb` and `configs/factor_xa/`. Decisions below date from 2026-12-17. The first system built from them has no disulfide bonds; the correction (`specbond.dat`, `pdb2gmx -merge all`, `protocol_v2.toml`) is in `docs/factor_xa_topology_correction.md`. Validation is labelled **Linux** (GROMACS 2025.4 conda-forge, 2 cores) or **native** (macOS arm64).

## Agreed configuration

CHARMM27 / TIP3P, apo Factor Xa (chains A and L), structural Ca2+ retained, dodecahedron box 1.0 nm, 0.15 M NaCl with neutralisation,
Protein / Non-Protein thermostat groups, 2 fs with h-bond constraints. The Ca2+ shell water is retained (decision of 2026-12-17). Final scientific decisions are in the last section.

## HETATM review (1FJS, 1.92 A)

| Record | Decision | Reason |
|---|---|---|
| CA A507 | keep | Structural Ca2+ coordinated by Asp70 OD2, Asn72 O, Gln75 O, Glu77 OE2, Glu80 OE2 and one water. |
| CL A508 | drop | 2.98 A from His83 NE2; treated as bulk ion, replaced by genion. |
| GOL x6 | drop | Cryoprotectant. |
| Z34 A500 | drop | Co-crystallised inhibitor; apo simulation. Holo runs need ligand parameterisation (not done). |
| HOH x163 | `keep_coordinating`: keep HOH A612 only | Only this water lies within 3.0 A of Ca2+; the other 162 are dropped and the box is re-solvated. |

Ca2+ parameters: `charmm27.ff/ions.itp` `CA` / type `CAL`, +2, sigma 0.2436 nm, eps 0.502 kJ/mol (Beglov-Roux) with NBFIX. Implementation:
protein-only `pdb2gmx`, then the Ca coordinates are inserted after the protein (before any retained water, so the solvent stays contiguous for
`genion`) and `CA 1` is added to `[ molecules ]`. Net charge protein (-2) + Ca (+2) = 0.

`genion` chooses the waters it replaces at random; `[system].genion_seed` now fixes this and is recorded in `system.json`.
**Linux:** two builds with the same seed give the same `solv_ions.gro` hash and the same comment-stripped topology fingerprint
(`system.json: topology_fingerprint`; the raw `topol.top` differs because pdb2gmx writes user, host and date into it).

## Histidine protonation

Changed from the previous table: **A145 HSE -> HSD**. All other states are unchanged. The built topology confirms `HISD` at A57 and A145, `HISE` at A83, A91, A199 and L101
(**Linux**, `topol_Protein_chain_*.itp`).

| Residue | Assigned | X-ray geometry (no H) | PROPKA / PDB2PQR, pH 7 | Confidence and what could be wrong |
|---|---|---|---|---|
| A57 (catalytic) | HSD | ND1...Asp102 OD2 2.78 A, as in the Asp-His-Ser charge relay | HSP, pKa about 7.1-7.2 (borderline) | Medium. HSD is the standard resting tautomer of the triad His. A fraction of HSP at pH 7 is plausible; HSP would add a +1 charge near the pocket and Asp102. |
| A83 | HSE | ambiguous | HSE | Medium-low. Cl- A508 was 2.98 A from NE2, which fits an H on NE2 in the crystal but that ion is dropped here. |
| A91 | HSE | HSE | HSD | **Low: the one real disagreement** between geometry and PROPKA. Not resolvable from the data at hand. |
| A145 | **HSD** | HSD-like: ND1 near Thr144 O | HSD | Medium-high: both lines of evidence agree. |
| A199 | HSE | ambiguous | HSE | Medium-low. |
| L101 | HSE | ambiguous | HSE | Medium-low. |

What this does and does not support: the assignments are fixed for every replica, so replicas cannot sample protonation uncertainty. A 1-3 ns trajectory does not exchange protons.
Conclusions about the pocket therefore carry the A57 and A91 assumptions. A sensitivity run is possible without code changes: copy `protocol.toml`, change `[system.histidine]`
and the two `output_dir` entries, and pass `--protocol`. It is not run. The geometry column is reasoning from heavy-atom contacts in the crystal; PROPKA is an empirical estimate for a static structure.
Neither is a measurement of the tautomer in solution.

## Ca2+ coordination waters

Decision (2026-12-17): `[system.hetatm] HOH = "keep_coordinating"` keeps crystal waters whose O is within `[system].ion_shell_cutoff_a` (3.0 A) of a kept ion. In 1FJS that is exactly one water, HOH A612, 1.83 A from Ca2+; the five other ligands are protein atoms.
Rationale: it preserves the experimentally observed six-coordinate shell. Without it, `solvate` places no water within 4.5 A of Ca2+ (Linux, static), so the system would start five-coordinate with an empty site.
Caveat: 1.83 A is short for Ca2+...O, so the crystal position of this water is itself uncertain, and its initial orientation (hydrogens) is built, not observed.

Verification (**Linux**, real GROMACS 2025.4; `prepare` now enforces the first four points on every build and records them in `system.json: retained_water_check`):

| Check | Result |
|---|---|
| Parameterised as TIP3P | pdb2gmx converts HOH to `SOL` and adds H; after `solvate` and `genion` the whole solvent is one `SOL` molecule type in the tpr (`moltype 3 "SOL"`, 11,702 molecules = 1 crystal + 11,701 added), using `charmm27.ff/tip3p.itp` SETTLE (doh 0.09572 nm, dhh 0.15139 nm) |
| Preserved through solvation and ion placement | one water within 0.30 nm of Ca2+ in `solv_ions.gro` (0.183 nm); `genion` replaced other waters (36 Na+, 36 Cl-), and `prepare` aborts if the shell water is lost |
| Not duplicated | the water list is in OW/HW1/HW2 triplets; all oxygen coordinates are unique; no other oxygen within 0.15 nm of the shell water; structure and topology both count 11,702 waters |
| Insertion order | Ca2+ is inserted before the retained water, so the solvent block stays contiguous for `genion` (it failed with "solvent group SOL is not continuous" when Ca2+ was appended after the water; fixed) |
| Geometry | built H positions give O-H 0.0996/0.1004 nm and H-O-H 109.1 degrees; after steepest-descent minimisation (converged, 984 steps, Epot -6.2032e5 kJ/mol) O-H 0.0958/0.0954 nm, 104.4 degrees, Ca2+...O 2.26 A; Ca2+ site coordination number 6 |
| Charge | `grompp -maxwarn 0` reports no net-charge warning (protein -2, Ca2+ +2, 36 Na+ and 36 Cl- balance) |

The old structural-water-free build is still reproducible by setting `HOH = "drop"`; the code path is covered by an integration test.

## Sodium: crystallographic site versus sodium in the solvated system

Two different statements, kept apart:

1. **No crystallographic Na+ in the input.** 1FJS has no Na+ (HETATM residues: CA, CL, GOL, HOH, Z34; checked), and no Na+ is placed in the Factor Xa Na+ site.
2. **Sodium is present in the solvated system.** `genion` adds 36 Na+ and 36 Cl- (0.15 M plus neutralisation) at random solvent positions (seeded, so reproducible). The system is therefore not sodium-free.
   These are bulk ions. Whether any of them occupies the Na+ site is not imposed and **not guaranteed**: at the start the site is empty by construction, because the site is buried, and entry or binding during a run is possible but is neither expected nor tested here.

Factor Xa has a Na+ site between the 186- and 220-loops with Tyr225 carbonyl contributions
([Vogt et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3050025), abstract level, not read in full; [Rezaie and He 2000](https://doi.org/10.1021/bi992006a), abstract level, not read in full: the Na+ and Ca2+ loops are
allosterically linked). A related MD study of FIXa reports that Na+ reduces fluctuations in the 217-225 and 70-80 loops ([PMC6443445](https://pmc.ncbi.nlm.nih.gov/articles/PMC6443445), abstract level, not read in full).
The 70-80 segment contains the Ca2+ ligands Asp70 to Glu80.

Accepted limitation for the initial study (2026-12-17): the site occupancy is undefined and probably empty, so ensembles may differ from Na+-bound Factor Xa in the S1 pocket (Asp189, used for docking) and in the Ca2+ loop. Describe results as "Factor Xa with an unoccupied Na+ site (occupancy not controlled)", never as Na+-bound or as simulated without sodium.
Adding a structural Na+ needs a Na+-bound coordinate source (not 1FJS). Not covered by any diagnostic: residues 217-225, and whether a bulk Na+ approaches the site; both are cheap analysis additions for later.

## Thermostat groups and MDP validation

Groups: `Protein` and `Non-Protein` (GROMACS default index groups). **Linux, built system:** Protein 4,417 atoms; Non-Protein 35,179 atoms (11,702 waters x 3 + 36 Na+ + 36 Cl- + 1 Ca2+); the two groups partition all 39,596 atoms, and the Ca2+ atom is in Non-Protein
(`check_thermostat_groups`, also run at the end of `prepare` and recorded in `system.json`). The index names it `non-Protein`; GROMACS matches names case-insensitively. Real `grompp -maxwarn 0` accepts the three dynamic MDPs and reports degrees of freedom
11,071.59 (Protein) and 70,428.41 (Non-Protein), 81,500 in total (the earlier water-free build has 81,518 for 9 more atoms; its non-Protein group has 70,446.41).

Why this split: Ca2+ alone would be a one-atom group with no usable temperature, so it belongs with the solvent; V-rescale gives canonical sampling for either choice, so the split is conventional rather than required, and it prevents a protein-solvent
temperature offset from hiding in a single global thermostat. `tau_t = 1.0 1.0` ps, `ref_t = 300 300` K, `gen_temp = 300` K.

`python -m protein_md validate-mdp` (pure Python, also unit-tested) checks every stage: group names, one `tau_t` and `ref_t` per group, canonical thermostat, h-bond constraints with dt <= 2 fs, CHARMM non-bonded settings (PME, force-switch, `rvdw_switch` < `rvdw` = `rcoulomb` >= 1.2 nm,
`DispCorr = no`) in every stage including minimisation, `-DPOSRES` matching each stage's `restrain` flag, velocity generation only in NVT with `continuation` the inverse, C-rescale only with `tau_p` >= 2 ps and `refcoord_scaling = com` in restrained NPT, and no hard-coded seeds.

Other findings from the audit (**Linux grompp, not native**):

- `nvt`/`npt`: GROMACS notes that COM motion removal with position restraints "might cause artifacts"; the note is the known one for restrained equilibration, with negligible effect for a macromolecule, and `-maxwarn 0` is unaffected (it is a NOTE).
- `nsttcouple`, `nstpcouple`, `nstcalcenergy` stay at defaults (`-1`, `-1`, 100); `nstcomm` 100; PME order 4, grid 56x56x56 (spacing 0.148 nm); Lincs order 4.
- `tau_t = 1.0` ps with the two groups and V-rescale; `ld_seed` is documented to seed V-rescale ([GROMACS mdp options](https://manual.gromacs.org/current/user-guide/mdp-options.html)). The page does not tie `ld_seed` to the C-rescale barostat; it is injected anyway.
- Not changed because it was not found wrong, but worth stating: the position-restraint constant is the pdb2gmx default (1000 kJ mol^-1 nm^-2), the Ca2+ ion is not restrained, and NVT starts with Maxwell velocities at 300 K directly rather than a heating ramp.

## Replicas, seeds and reproducibility metadata

Layout: `results/factor_xa/em/` is shared (steepest descent has no random input); `results/factor_xa/replicas/rNN/{nvt,npt,md}/` is per replica, with `replica.json` beside the stages.

| Item | Where |
|---|---|
| velocity seed per replica | `[replicas].gen_seeds` in `protocol.toml` (731905, 262144, 918273); injected as `gen_seed` into every dynamic stage |
| thermostat/barostat noise seed | `ld_seed` = 1 + (first 8 hex digits of sha256 of `"<gen_seed>:<stage>"`) mod (2^31 - 2), so one recorded number reproduces all of them |
| rendered MDP | `<stage>/<stage>.mdp` (source MDP plus the injected block), hashed into `inputs.json` and the run record; GROMACS' own `mdout.mdp` is written by `grompp` |
| replica metadata | `replica.json`: seeds per stage, `protocol_sha256` (the approval flag excluded), `system.json` hash, gmx version, git state, hardware, creation time |
| run record | `experiments/factor_xa/runs/<time>-<stage>-rNN.json`: seeds, `mdp_sha256`, thermostat degrees of freedom parsed from `grompp.log`, ns/day, input hashes, whether it resumed and the checkpoint hash at start |
| guard | a changed seed, protocol or system makes `ensure_replica` refuse the existing replica directory; a changed MDP, topology or `--length-ns` makes the stage refuse until `--restart` (the old attempt is archived) |

All replicas start from the same minimised structure: they sample independent velocities and thermostat noise, **not independent starting conformations**, and they share the protonation, Ca2+ and Na+ choices above.
Treat the spread between replicas as a lower bound on uncertainty about the crystal-derived ensemble.

Production length is not stored in the protocol: `python -m protein_md run md --replica N --length-ns X` sets `nsteps` (the MDP's 1 ns is a placeholder). Resuming needs the same `--length-ns`, because the length is part of the input digest.

## Ca2+ coordination diagnostics

`python -m protein_md analyze ca-site --replica N` writes `results/factor_xa/analysis/rNN/ca_site.json`. Ligand atoms (`[ca_site]` in `analysis.toml`) are resolved against frame 0 as the nearest matching atom by minimum-image distance, because chain A and chain L both use PDB residue numbers.
Reported: per-ligand mean, standard deviation, maximum and first-frame distance, frames beyond 0.35 nm (a lost ligand), fraction of frames with all five protein ligands within 0.30 nm, water oxygens in the 0.30 nm shell (mean, range, frames with none), the coordination-number distribution,
water joins/leaves/distinct waters, and nearest-water distance. Thresholds are in the config; they are screening values, not accepted criteria for a stable site. **Linux:** unit tests on synthetic trajectories (including periodic images and duplicate residue numbers) and a one-frame reading of the minimised structures
(coordination number 6 with the retained water; 5 if waters are dropped). Trajectory results: notebook 11.

## Execution order

1. `prepare` (pdb2gmx, Ca insertion, editconf, solvate, `ions.mdp` grompp, seeded genion, group and shell checks). Read `system.json`. No dynamics.
2. `em` once, shared. It needs only the built system, and every later stage needs its output.
3. `benchmark` after `em`: a short mdrun of the NVT tpr (5000 steps by default) per `--ntomp`, so the thread count is chosen before spending hours on equilibration. It needs the minimised coordinates, which is why it follows `em`. Throughput measured on the restrained NVT system is close to, not identical to, production; the NPT run record's `ns_per_day` gives the check without extra cost.
4. `nvt` (100 ps, restrained, per replica): temperature equilibration with `gen_vel`; box fixed. Check: group temperatures at 300 K.
5. `npt` (100 ps, restrained, per replica, continues from the NVT checkpoint): density and box equilibration with C-rescale. Check: density and box volume plateau. 100 ps is short for box relaxation of a solvated protein; extend only by re-running with a longer MDP (inputs change, `--restart`).
6. `md` (unrestrained, per replica, `--length-ns`): continues from the NPT checkpoint. The first part of production is discarded by diagnostics (RMSD, Ca2+ site, energies), not by a fixed number.

Order rationale: minimise before velocities exist; restrain the protein while the solvent relaxes; fix volume before pressure coupling; benchmark only needs minimised coordinates; production is last and the only stage whose length is a free choice.

## Validation status

- **Linux:** the unit and integration suite, including real pdb2gmx/genion/grompp on 1FJS, passes. Minimisation of the first build (retained water, HSD at A145, seeded genion) converged in 984 steps (Epot -6.2032e5 kJ/mol); the water-free variant converged in 798 steps (-6.1625e5). Different systems; not comparable as quality measures.
- **Runs:** the first system ran natively and on a rented GPU; the corrected system ran as three 10 ns replicas (`docs/factor_xa_runpod_provenance.md`, notebooks 10 to 12).

## Final scientific decisions (2026-12-17, user-confirmed)

| Topic | Decision |
|---|---|
| Force field, water, state | CHARMM27 / TIP3P, apo Factor Xa (chains A, L), dodecahedron 1.0 nm, 0.15 M NaCl |
| Ca2+ A507 | kept, Beglov-Roux parameters |
| Ca2+ shell water | HOH A612 retained (`keep_coordinating`, 3.0 A), verified as above |
| Other HETATM | CL A508, GOL, Z34, 162 other waters dropped |
| Histidines | A57 HSD, A83 HSE, A91 HSE, A145 HSD, A199 HSE, L101 HSE (uncertainties above) |
| Sodium | no crystallographic Na+; 36 bulk Na+ from genion; Na+-site occupancy uncontrolled (accepted limitation) |
| Thermostat | Protein / Non-Protein, tau_t 1.0 ps, 300 K |
| Replicas | three: seeds 731905, 262144, 918273; shared minimisation, so replicas differ in velocities and thermostat noise only |
| Production length | not fixed; set per run with `--length-ns` after the native benchmark |
| Approval | `approved = true` for the first protocol on 2026-12-17 and for `protocol_v2.toml` on 2026-12-18 |

## Open items

1. Sensitivity run for the uncertain histidines (A57, A91).
2. Longer restrained NPT: the first run's production density sat about 4 kg/m3 above the end of NPT.
3. Residues 217-225 and Na+ approach: described in notebook 11; no Na+ site is claimed.
4. The apo model starts from the ligand-bound pocket geometry.
