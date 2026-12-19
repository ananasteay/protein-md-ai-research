# Boltzmann generators and conformer selection: results and limitations

Status: report of completed work (2026-12-19). Part 1 and Part 2 use alanine dipeptide on a Linux CPU (2 cores, OpenMM 8.6.1,
PyTorch 2.10); Part 3 uses GROMACS 2025.4 on one RTX 4090. Nothing was repeated on a second platform. Numbers come from the
stored records (`experiments/*/baselines/`, `experiments/conformer_selection/confirmatory/`, `experiments/factor_xa_v2/`) and the
executed notebooks. Methodology: `research/methodology/`. Commands: `docs/runbook.md`.

## Summary

| Part | Question | Outcome |
|---|---|---|
| 1. Boltzmann generator | Can importance reweighting make a RealNVP flow an unbiased sampler of alanine dipeptide? | Reweighted populations reach the reference noise floor; ESS is at most a few percent and highly draw-dependent. Energy-aware training did not help. |
| 2. Stage A selection | Does flow-guided frame selection recover a rare state better than classical selectors? | No. The frozen positive criterion was not met; flow-guided was far below PCA + K-means, farthest-point and GMM. |
| 3. Factor Xa, Stage B | Do replica-derived selections cover held-out pocket conformations better than random? | No. The pre-set 10% gate was not met at any budget. |

Not claimed anywhere: equilibrium sampling of a protein, binding or affinity, drug discovery, speed-up over MD. Docking (Stage C) was not started.

## Part 1. Boltzmann generator on alanine dipeptide

### Question
Can a RealNVP flow on internal coordinates, trained on reference MD of alanine dipeptide in implicit solvent, be turned into an asymptotically unbiased sampler by importance reweighting against the OpenMM energy, and does energy-aware training help?

### Setup
- System: ACE-ALA-NME, Amber ff99SB-ILDN + OBC2, 300 K, no cutoff. The same OpenMM system generates the reference MD and evaluates energies. Evaluator and MD potentials agree to 0.002 kJ/mol on 500 frames.
- Reference: 14 independent Langevin trajectories (4 ns each, 1 fs step, seeds 20261217+i), all started from one minimised structure. Split by trajectory: 12 train, 1 dev, 1 test.
- Coordinates: 60 internal degrees of freedom (21 bonds, 20 angles, 19 torsions) via a Z-matrix; exact Cartesian log-Jacobian, verified against autograd (`tests/test_internal.py`). Torsions are cut at their lowest-density angle and logit-transformed.
- Models: full-covariance Gaussian baseline; RealNVP (8 layers, 256 hidden) trained by (i) NLL only, (ii) NLL + KL term with weight 0.1 or 10 (energy-aware; `soft_cap` used in training only).
- Evaluation: 50,000 samples per model; weights log w = −u − log q; Kish ESS; Jensen–Shannon divergence of binned Ramachandran distributions against the pooled reference.

### Results (series B, 12 training trajectories)
| model | ESS | ESS / N | JS unweighted | JS reweighted | test NLL |
|---|---|---|---|---|---|
| Gaussian baseline | 4 | 0.007% | 0.216 | 0.597 | −113.9 |
| RealNVP NLL | 1327 | 2.65% | 0.032 | 0.023 | −125.8 |
| RealNVP + KL 0.1 | 79 | 0.16% | 0.023 | 0.061 | −126.1 |
| RealNVP + KL 10 | 554 | 1.11% | 0.033 | 0.038 | −125.4 |

- **ESS is a single draw.** The table uses the pipeline's evaluation seed. Redrawing 50 000 samples of the same trained NLL flow with six evaluation (sampling) seeds gives ESS 1327 (the pipeline seed, the largest), 1.8, 53, 623, 627 and 824 (median 625; notebook 03), so the 2.65% efficiency is an upper-end value, not an expectation. This is sampling variance of one model; independent training seeds were not run, so training-seed variance is unmeasured. The ESS of the other variants was drawn once and has the same uncertainty.
- Reference noise floors: test-vs-train JS 0.025; single trajectory vs pooled 0.018–0.026 (one outlier, 0.097).
- The NLL flow's reweighted JS (0.023) is at the noise floor of the reference, so this metric cannot distinguish it from reference-quality sampling at this resolution. It does not show equilibrium sampling.
- Data-size ablation (series A, 4 training trajectories, `experiments/alanine_dipeptide/baselines/series_A_4traj/`): NLL ESS 161 (0.32%), reweighted JS 0.099. Going from 4 to 12 trajectories raised the single-draw ESS about 8× for the NLL model (given the seed dependence above, the size of this ratio is uncertain; the held-out NLL trend in notebook 02 is the firmer evidence). The noise floor differs between series (0.046 vs 0.025; the pooled/train reference pools differ), so JS values are not directly comparable across series; ESS is the cleaner comparison.
- Energy-aware training did not improve ESS over NLL-only training in either series. Series A also had an unstable KL weight of 1.0 (ESS 5). Each variant was run once with one seed; differences between variants are not established.
- Latent Metropolis (64 chains, 2700 post-burn-in steps, acceptance 0.29): ESS(cos φ) ≈ 890 from 192k energy calls, τ ≈ 194 steps. The run is only about 14 τ long, so the τ estimate is flagged unreliable; chains start from the flow prior. Per energy call the comparison with reweighting depends on the draw: reweighting gives 0.04–26 ESS per 1000 calls across six seeds, MCMC about 2–3 (notebook 03; MCMC ESS estimates differ by about 2x between the notebook and the pipeline run).

### Limitations
- α_L is almost unsampled by the reference: its pooled population is 0.022 ± 0.081 across trajectories, dominated by trajectory 2 (about 30% α_L). The flow assigns α_L ≈ 0.004 after reweighting. Neither the reference nor the model can validate that region; no claim about α_L is made.
- All trajectories share one starting structure; 4 ns is short relative to the slowest transitions, so reference populations are uncertain (see per-trajectory spread).
- Single seeds, one test trajectory, one system. No hyperparameter search was done and no tuning used the test split.
- Importance weights have ESS of at most a few percent and it varies by orders of magnitude between draws; reweighted estimates carry weight-driven variance that the bootstrap interval in `evaluation.json` only partly captures.
- Training cost (274 s NLL on 2 CPU cores) is not amortised in any speed comparison; no acceleration over MD is claimed.
- Alanine dipeptide in implicit solvent is a toy system. Nothing here supports claims about drug discovery, binding affinity or protein-scale sampling.

## Part 2. Conformer selection, Stage A

**Design.** Frozen before the run (`experiments/conformer_selection/confirmatory_protocol.md`, decision rules R1 to R11, freeze record hashing the protocol, sources and inputs; 18 documented deviations in `deviations.md`). Candidate pools are real frames from the 12 training trajectories with the rare αL state resampled to a stated fraction; selectors pick k frames; the primary outcome is the fraction of selections containing at least one αL frame. The test trajectory was not read.

**Result (primary cell: F-tor features, αL fraction 2%, k = 5, 320 pools).**

| Selector | Recall |
|---|---|
| farthest-point | 1.000 |
| KDE inverse density | 1.000 |
| PCA + K-means | 0.997 |
| GMM | 0.744 |
| flow k-center | 0.741 |
| flow-guided (primary) | 0.213 |
| random | 0.103 |

- Flow-guided is lower than PCA + K-means (difference −0.78, 95% CI −0.81 to −0.76) and GMM (−0.53, −0.58 to −0.48). The positive criterion is false at k = 3, 5 and 8.
- Flow-guided versus random is inconclusive at the 0.10 margin: difference 0.109, 95% CI 0.069 to 0.148. A difference is detected, but equivalence is not shown.
- The design check gives power 0.998 for equivalence at the observed SD, so the inconclusive reading is not a power failure.

**Limits.** Intervals measure variation over pool draws from the same 12 trajectories, not over trajectories or simulations. The αL material of every pool is one long excursion in one trajectory plus two single-frame visits, so 320 pools are not 320 independent observations and this run is not an independent replication of the pilot. One molecule, one flow architecture and one feature set carry the primary result.

## Part 3. Factor Xa (PDB 1FJS)

**System.** Apo human Factor Xa (chains A and L), CHARMM27 / TIP3P, structural Ca2+ and one coordinating crystal water kept, 0.15 M NaCl, three 10 ns replicas (seeds 731905, 262144, 918273). Preparation decisions: `docs/factor_xa_preparation.md`.

**Topology defect and correction.** The first production run (`results/factor_xa/`) had no disulfide bonds: `pdb2gmx` links S–S pairs only within about 10% of the 0.2 nm in its `specbond.dat`, the 1FJS pairs are 0.229 to 0.245 nm apart, and chains were built as separate molecules so the interchain bond could not form. In that run the eight pairs drifted to 3.65–5.55 Å. It is kept unchanged as a reduced system and excluded from conclusions. The correction (project `specbond.dat` at 0.24 nm and `-merge all`) gives 8 of 8 bonds, enforced by checks in `prepare` and a gate before every stage (`docs/factor_xa_topology_correction.md`).

**Corrected run.** Executed on a RunPod Secure Cloud RTX 4090 (EU-RO-1) for about $0.98 (`docs/factor_xa_runpod_provenance.md`).

- All eight disulfides are present in the compiled topology and stay at 2.02–2.03 Å. No GROMACS warnings or LINCS lines.
- Throughput 961–964 ns/day; temperature 299.98–300.04 K; density 1022.3–1022.4 kg/m³.
- Two equilibration stages (replica 2 NPT, replica 3 NVT) exceeded the pre-set potential-energy drift limit of 25 kJ/mol/ps (+29.7 and +25.2). They were accepted by a documented review; the failing check is kept unmodified.
- The Ca2+ site stays six-coordinate, with one 5 ps Glu77 excursion in replica 2 (0.41 nm).
- Pocket descriptors do not differ between replicas beyond within-replica noise: between/within ratios 0.48, 0.69, 0.99, 1.10 and 1.23 for five descriptors, higher for the His57–Asp102 distance (3.4) and the 99-loop RMSD (about 3.5).

**Stage B (leave-one-replica-out; exploratory, not confirmatory).** Frames of two replicas are thinned to roughly independent samples (pools of 24 to 32 frames), k frames are selected, and the mean all-atom pocket RMSD of every frame of the third replica to its nearest selected frame is measured (19 pocket residues, fixed from 1FJS before the trajectories existed; 7 selectors, 10 seeds for stochastic ones, 200 random draws per fold and k). Gate: a selection claim is made only if the best selector lowers the mean held-out RMSD by at least 10% relative to the median random draw. The 10% threshold is a descriptive choice, not a statistical test, and three folds allow no interval that excludes zero.

| k | Best selector, gain over random (fold mean) | Worst fold | Gate |
|---|---|---|---|
| 3 | 3.6% | 2.5% | not met |
| 5 | 3.5% | 0.3% | not met |
| 8 | 1.7% | 0.4% | not met |

Flow-guided selection was not better than random. With three replicas of 10 ns and pools this small, a negative result says the replicas did not differ enough to select from; it does not show that selection cannot work on longer or more diverse sampling.

**Limits.** Apo model built from a ligand-bound crystal pocket; histidine states set by hand (His57 and His91 uncertain); 100 ps position-restrained equilibration; GPU production is not bit-reproducible although seeds are fixed; no external check against experimental Factor Xa complexes and no docking were done.

## Reproduce

`docs/runbook.md`. Notebooks 00 to 03 reproduce Part 1, 05 to 09 Part 2, 10 to 12 Part 3.
