# Boltzmann Generator on alanine dipeptide — sandbox validation report (draft)

Status: draft. All numbers come from a Linux CPU sandbox run (2 cores, OpenMM 8.6.1, PyTorch 2.10), not from native macOS. Figures are regenerated in `notebooks/` (executed, inline) and by the CLI into the git-ignored `results/`; small evaluation baselines: `experiments/alanine_dipeptide/baselines/`; manifest: `experiments/alanine_dipeptide/manifest.json`. Factor Xa MD has not been run (protocol awaiting approval), so this report contains no Factor Xa results.

## Question
Can a RealNVP flow on internal coordinates, trained on reference MD of alanine dipeptide in implicit solvent, be turned into an asymptotically unbiased sampler by importance reweighting against the OpenMM energy, and does energy-aware training help?

## Setup
- System: ACE-ALA-NME, Amber ff99SB-ILDN + OBC2, 300 K, no cutoff. The same OpenMM system generates the reference MD and evaluates energies. Evaluator and MD potentials agree to 0.002 kJ/mol on 500 frames.
- Reference: 14 independent Langevin trajectories (4 ns each, 1 fs step, seeds 20261217+i), all started from one minimised structure. Split by trajectory: 12 train, 1 dev, 1 test.
- Coordinates: 60 internal degrees of freedom (21 bonds, 20 angles, 19 torsions) via a Z-matrix; exact Cartesian log-Jacobian, verified against autograd (`tests/test_internal.py`). Torsions are cut at their lowest-density angle and logit-transformed.
- Models: full-covariance Gaussian baseline; RealNVP (8 layers, 256 hidden) trained by (i) NLL only, (ii) NLL + KL term with weight 0.1 or 10 (energy-aware; `soft_cap` used in training only).
- Evaluation: 50,000 samples per model; weights log w = −u − log q; Kish ESS; Jensen–Shannon divergence of binned Ramachandran distributions against the pooled reference.

## Results (series B, 12 training trajectories)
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

## Limitations
- α_L is almost unsampled by the reference: its pooled population is 0.022 ± 0.081 across trajectories, dominated by trajectory 2 (about 30% α_L). The flow assigns α_L ≈ 0.004 after reweighting. Neither the reference nor the model can validate that region; no claim about α_L is made.
- All trajectories share one starting structure; 4 ns is short relative to the slowest transitions, so reference populations are uncertain (see per-trajectory spread).
- Single seeds, one test trajectory, one system. No hyperparameter search was done and no tuning used the test split.
- Importance weights have ESS of at most a few percent and it varies by orders of magnitude between draws; reweighted estimates carry weight-driven variance that the bootstrap interval in `evaluation.json` only partly captures.
- Training cost (274 s NLL on 2 CPU cores) is not amortised in any speed comparison; no acceleration over MD is claimed.
- Alanine dipeptide in implicit solvent is a toy system. Nothing here supports claims about drug discovery, binding affinity or protein-scale sampling.

## Reproduce
See `docs/runbook.md` §5. Methodology: `research/methodology/boltzmann_generator.md`.
