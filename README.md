# protein-md

Molecular dynamics, trajectory analysis, Boltzmann generators and conformer selection. Three studies share one workflow layer:

- **Alanine dipeptide (Boltzmann generator).** A RealNVP flow on internal coordinates with an exact Jacobian, trained on
  OpenMM reference trajectories and corrected by importance reweighting against the OpenMM energy (notebooks 00-04).
  Reweighted populations reach the reference noise floor; effective sample size is low (a few percent) and varies by
  orders of magnitude between draws.
- **Conformer selection, Stage A (alanine dipeptide).** A pre-registered comparison of density-guided and classical
  selectors on controlled rare-state resampling pools (notebooks 05-09). The frozen confirmatory run did not support the
  hypothesis that flow-guided selection beats the classical selectors. Inference is conditional on the reference
  trajectories.
- **Factor Xa (PDB 1FJS), Stage B.** A staged, resumable GROMACS protocol and trajectory analysis (notebooks 10-12).
  The first production run lacked all eight disulfide bonds because `pdb2gmx` did not link them
  ([topology correction](docs/factor_xa_topology_correction.md)); it is kept as a reduced system and not used for
  conclusions. The corrected system ran as three 10 ns apo replicas on a rented RTX 4090
  ([provenance](docs/factor_xa_runpod_provenance.md)). It is stable and keeps its Ca2+ site. A leave-one-replica-out
  selection test did not reach its pre-set 10% gate at k = 3, 5 or 8 (best selector, mean gain over random 3.6%, 3.5%, 1.7%).

These are method validations on small systems. No result here concerns equilibrium sampling of proteins, binding
affinity, drug discovery or speed-up over MD. Docking (Stage C) has not been started. A short summary of the completed work is in
[`research/summary.md`](research/summary.md); the detailed results and limitations are in
[`research/report.md`](research/report.md).

## Layout

| Path | Content |
|---|---|
| `src/protein_md/` | Science package: `gromacs/` (system preparation, stage runner), `analysis/`, `generative/` (flows, energy, training, MCMC), `selection/` (pools, selectors, frozen protocol), `screening/` (docking-benchmark metrics), `notebook.py` |
| `notebooks/` | Executed notebooks `00`-`12`; the superseded disulfide-free v1 notebooks are in the git-ignored `archive/` |
| `configs/` | Experiment and protocol configuration |
| `experiments/` | Manifests, run records, small inputs, stored baselines, and the conformer-selection protocol, deviations and freeze record |
| `research/` | `methodology/` (design and definitions), `summary.md` (short summary of the completed work) and `report.md` (detailed results and limitations) |
| `docs/` | `runbook.md`, Factor Xa preparation, topology correction, RunPod provenance and execution plan |
| `tests/` | Science tests (`unittest`) |
| `results/` | Generated trajectories, checkpoints and figures; git-ignored |

## Setup

Two conda environments are used: `md-research` (`environment.yml`) runs GROMACS and the trajectory analysis;
`bg-research` (`environment-bg.yml`) runs the Boltzmann generator and the notebooks. Both install this package in
editable mode, which is required because the code resolves `configs/`, `experiments/` and `results/` relative to the
checkout. Run the commands from the repository root.

```bash
# 1. GROMACS and trajectory analysis
conda env create -f environment.yml
conda activate md-research
pip install -e .
python -m protein_md smoke                      # gmx found, Factor Xa input hashes match; the bg part is skipped

# 2. Boltzmann generator and notebooks
conda env create -f environment-bg.yml
conda activate bg-research
python -m protein_md smoke                      # about 10 s: tiny reference MD, round trip, 3-epoch training, sampling
python -m unittest discover -s tests            # about 20 s
jupyter lab notebooks/                          # start Jupyter from bg-research so the "python3" kernel is this env
```

If `conda env create` cannot resolve a package on Apple silicon, create the environment manually and let pip install
the rest: `conda create -n bg-research python=3.11 openmm mdtraj && conda activate bg-research && pip install -e ".[notebooks,validation]"`.
The science tests and notebooks were run on Linux x86-64; Factor Xa production ran on a rented GPU and on macOS. The smoke test is the first thing to run on a new machine.

## Artifacts: cached, pretrained and full runs

Nothing generated is stored in Git. Each stage can be reused from `results/` or recomputed:

| Tier | What | Where | How to get it | Cost to recompute |
|---|---|---|---|---|
| Precomputed baselines | Evaluation JSON and training logs of the command-line pipeline | `experiments/alanine_dipeptide/baselines/` | in Git | about 1.5 h on 2 cores |
| Conformer-selection baselines | Pilot rows and the reduced confirmatory run (per-pool table, density rows, manifest, `analysis.json`) | `experiments/conformer_selection/` | in Git | about 2.6 h on 2 cores for the confirmatory run |
| Cached reference data | 14 OpenMM trajectories, 4 ns each (15 MB) | `results/alanine_dipeptide/reference/` | artifact bundle, or `PROTEIN_MD_GENERATE_REFERENCE=1` | about 8 min per trajectory and core |
| Pretrained checkpoints | NLL, KL 0.1 and KL 10 RealNVP, training logs, data-size sweep | `results/notebooks/alanine_dipeptide/train/` | artifact bundle, or `PROTEIN_MD_TRAIN=1` in notebook 02 | about 20 min on 2 cores |

The artifact bundle `protein-md-artifacts.tgz` is produced by the Linux run documented in the notebooks and is listed with
SHA-256 hashes in `experiments/alanine_dipeptide/artifacts.json`, which also records the SHA-256 of the bundle itself (`bundle_sha256`; check it with `shasum -a 256 protein-md-artifacts.tgz`). It is not part of the Git history; attach it to a release or
keep it next to the checkout, then unpack it from the repository root:

```bash
tar -xzf protein-md-artifacts.tgz        # creates only files under results/
python -m protein_md smoke               # the last lines list which artifacts are present and unmodified
```

## Notebooks

Run `jupyter lab notebooks/` in `bg-research`. Every notebook starts with `nbx.setup()`, which checks the checkout and prints
the platform and package versions. Order: `00` to `03` is the Boltzmann generator; `04` is independent; `05` to `09` is Stage A
of the conformer-selection study; `10` to `12` analyse the corrected Factor Xa run.

| # | Notebook | Content | Default run | Expensive part (explicit switch) |
|---|---|---|---|---|
| 00 | `00_importance_reweighting` | Reweighting and ESS on targets with exact answers | about 3 min | none |
| 01 | `01_alanine_dipeptide` | Reference MD, metastable states, internal-coordinate checks | seconds | `PROTEIN_MD_GENERATE_REFERENCE=1` generates missing trajectories; otherwise stops with instructions |
| 02 | `02_flow_training` | Flow training, baselines, data-size sweep, energy-aware stage | about 2 min, loads cached checkpoints | `PROTEIN_MD_TRAIN=1` retrains and rewrites the checkpoints |
| 03 | `03_sampling_and_mcmc` | Weights, ESS, populations, ablations, latent MCMC | about 3 min, needs the three checkpoints | none |
| 04 | `04_analysis_validation` | Analysis code against MDAnalysis on a public test trajectory | about 30 s | none |
| 05 | `05_rare_state_selection` | αL tally, thinning, rare-state pools, features, the six selectors | about 1 min, needs the reference trajectories | none |
| 06 | `06_latent_space_analysis` | Feature-space RealNVP: held-out density, latent diagnostics | about 2 min, needs the reference trajectories | none |
| 07 | `07_pilot_study` | G1 pilot (p = 1 %, 5 %), contrasts, inference tools on synthetic data | seconds, uses stored pilot rows in `experiments/conformer_selection/baselines/` | `python -m protein_md.selection pilot` |
| 08 | `08_experimental_design` | Pilot extension (p = 2 %, F-dist) and the confirmatory design written before the freeze | about 10 s, needs the reference trajectories (training split only) | none |
| 09 | `09_stage_a_results` | Frozen Stage A run: contrasts, positive criterion, equivalence, diagnostics, negative results | seconds, uses `experiments/conformer_selection/confirmatory/` | section 10 rebuilds pools |
| 10 | `10_factor_xa_validation` | Corrected Factor Xa run: integrity, disulfides, thermodynamics, structure | seconds from `experiments/factor_xa_v2/analysis/`; recomputing needs `results/factor_xa_v2/` | `analyze` CLI (see runbook) |
| 11 | `11_factor_xa_dynamics` | Ca2+ site, pocket descriptors, replica comparison | seconds, same inputs | same |
| 12 | `12_factor_xa_selection` | Stage B: leave-one-replica-out selection and its 10% gate | seconds, same inputs | none |

Set a switch before starting Jupyter, e.g. `PROTEIN_MD_TRAIN=1 jupyter lab notebooks/`. The stored outputs come from runs
with the switches on; cached runs reproduce them because sampling and evaluation are seeded, apart from bootstrap intervals in
notebook 02. Cells that load stored artifacts print `PRECOMPUTED {path, sha256}`; a cached notebook 02 prints `CACHED`.

## Command line

```bash
python -m protein_md bg --config configs/alanine_dipeptide/experiment.toml evaluate    # Boltzmann generator
python -m protein_md analyze --config configs/factor_xa/analysis_v2.toml --replica 1 run  # trajectory analysis, corrected system
python -m protein_md status                                                           # GROMACS stages
python -m protein_md analyze thermo path/to/npt.edr --terms Temperature Density          # energy terms of a stage
python -m protein_md.selection verify                                                 # frozen-protocol hashes (exit 1 on drift)
python -m protein_md smoke                                                            # installation check
```

See `docs/runbook.md` for the full sequence. `configs/alanine_dipeptide/experiment_4traj.toml` is the 4-trajectory
variant of the data-size comparison.

## Work in progress

A registry, read API, MCP tools, research agent and web workspace for browsing the experiment records are under development and are
not part of this repository's committed code. Nothing in the results above depends on them.

## License and attribution

Code and documentation are MIT-licensed (`LICENSE`). Third-party material:

- `references/md-intro-tutorial-main/` holds the license, readme and an executed copy of the GROMACS introductory
  tutorial by Cathrine Bergh, Maryam Majdolhosseini and Alessandra Villa (BioExcel / ENCCS), licensed
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); upstream:
  <https://gitlab.com/gromacs/online-tutorials/md-intro-tutorial>. The remaining tutorial files (data, images, CI and helper scripts) are not tracked.
- `experiments/factor_xa/input/1fjs.pdb` is the RCSB PDB entry 1FJS.
- The notebook workflow follows the public [bgflow](https://github.com/noegroup/bgflow) example notebooks. The code
  here is an independent implementation; no bgflow source is included.
- Notebook 04 uses test data from `MDAnalysisTests` (GPL), installed from PyPI and not redistributed here.
