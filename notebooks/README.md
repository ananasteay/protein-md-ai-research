# Notebooks

Executed on Linux x86-64 (CPU). The first cell of each notebook prints platform and package versions. Run modes (`PROTEIN_MD_GENERATE_REFERENCE`, `PROTEIN_MD_TRAIN`), artifact tiers and setup are described in the top-level `README.md`.

`PRECOMPUTED` marks artifacts loaded from `experiments/*/baselines/`; `CACHED` marks checkpoints of an earlier run.

| # | Notebook | Content |
|---|---|---|
| 00 | `importance_reweighting` | Importance sampling on Gaussians: weight variance, ESS and its collapse with dimension |
| 01 | `alanine_dipeptide` | Alanine dipeptide: reference MD, internal coordinates, Jacobian, reference noise floor |
| 02 | `flow_training` | RealNVP training (likelihood, mixed KL), reproducibility, data-size sweep |
| 03 | `sampling_and_mcmc` | Boltzmann reweighting, ESS, Jacobian ablation, latent-space MCMC |
| 04 | `analysis_validation` | Trajectory analysis code against MDAnalysis; frame selection on a public test trajectory |
| 05 | `rare_state_selection` | αL tally, thinning, pools, features and the six selectors |
| 06 | `latent_space_analysis` | Feature-space flow density and latent diagnostics |
| 07 | `pilot_study` | Stage A pilot (precomputed) and inference validation on synthetic data |
| 08 | `experimental_design` | Stage A design: margin, power, feasibility (written before the freeze) |
| 09 | `stage_a_results` | Stage A confirmatory result on the frozen protocol |
| 10 | `factor_xa_validation` | Factor Xa v2: integrity, thermodynamics and structure of three 10 ns replicas |
| 11 | `factor_xa_dynamics` | Factor Xa v2: calcium site, pocket and replica comparison |
| 12 | `factor_xa_selection` | Factor Xa v2 Stage B: selection on held-out replicas (negative at the 10 % gate) |

Notebooks 00–09 need the alanine dipeptide reference data; 05–09 also read `experiments/conformer_selection/`. Notebooks 10–12 read `results/factor_xa_v2/` and `experiments/factor_xa_v2/analysis/`.

The first Factor Xa run (no disulfide bonds) is superseded; its notebooks are kept in the git-ignored local `archive/` and are not used for conclusions (`docs/factor_xa_topology_correction.md`).
