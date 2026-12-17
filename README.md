# protein-md

Protein molecular dynamics, trajectory analysis and Boltzmann generators. The repository has two case studies and a
shared workflow layer:

- **Alanine dipeptide (Boltzmann generator).** A RealNVP flow on internal coordinates with an exact Jacobian, trained on
  OpenMM reference trajectories and corrected by importance reweighting against the OpenMM energy. Executed notebooks
  show every step, from reference data to latent-space MCMC.
- **Factor Xa (PDB 1FJS).** A staged, resumable GROMACS protocol, trajectory analysis (RMSD, contacts, hydrogen bonds,
  pocket features) and conformer selection. The production simulation has not been run: the protocol awaits approval of
  the histidine protonation and structural-ion decisions in `docs/factor_xa_preparation.md`.

Results are method validation on small systems. No claim is made about equilibrium sampling of proteins, binding
affinity, drug discovery or speed-up over MD.

## Layout

| Path | Content |
|---|---|
| `src/protein_md/` | `gromacs/` (stage runner, system preparation), `analysis/`, `generative/` (flows, energy, training, MCMC), `screening/` (docking-benchmark metrics), `notebook.py` (notebook helpers) |
| `notebooks/` | Executed research notebooks, `00`-`04` |
| `configs/` | Experiment and protocol configuration |
| `experiments/` | Manifests, small inputs and `baselines/` (evaluation JSON and training logs of the command-line pipeline) |
| `results/` | Generated trajectories, checkpoints and figures; git-ignored |
| `research/` | Methodology and report draft |
| `docs/` | Runbook and Factor Xa system-preparation notes |
| `tests/` | Unit and integration tests (`unittest`) |

## Setup on macOS

Two conda environments are used. `md-research` (your existing one) runs GROMACS and the trajectory analysis;
`bg-research` runs the Boltzmann generator and all notebooks. Both install this package in editable mode, which is
required because the code resolves `configs/`, `experiments/` and `results/` relative to the checkout.

```bash
cd ~/Documents/"protein-md-ai-research 2"

# 1. existing environment: add the package only (all dependencies are already installed there)
conda activate md-research
pip install -e .
python -m protein_md smoke                      # gmx found, Factor Xa input hashes match; the bg part is skipped

# 2. new environment for the Boltzmann generator and the notebooks
conda env create -f environment-bg.yml          # run from the repository root
conda activate bg-research
python -m protein_md smoke                      # about 10 s: tiny reference MD, round trip, 3-epoch training, sampling
python -m unittest discover -s tests            # about 20 s
jupyter lab notebooks/                          # start Jupyter from bg-research so the "python3" kernel is this env
```

If `conda env create` cannot resolve a package on Apple silicon, create the environment manually and let pip install
the rest: `conda create -n bg-research python=3.11 openmm mdtraj && conda activate bg-research && pip install -e ".[notebooks,validation]"`.
The environments were tested on Linux x86-64 only; the smoke test is the first thing to run on a new machine.

## Artifacts: cached, pretrained and full runs

Nothing generated is stored in Git. Each stage can be reused from `results/` or recomputed:

| Tier | What | Where | How to get it | Cost to recompute |
|---|---|---|---|---|
| Precomputed baselines | Evaluation JSON and training logs of the command-line pipeline | `experiments/alanine_dipeptide/baselines/` | in Git | about 1.5 h on 2 cores |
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
the platform and package versions; no path edits are needed. Order: `00` → `01` → `02` → `03`; `04` is independent.

| # | Notebook | Content | Default run | Expensive part (explicit switch) |
|---|---|---|---|---|
| 00 | `00_importance_reweighting_exact_tests` | Reweighting and ESS on targets with exact answers | about 3 min | none |
| 01 | `01_alanine_dipeptide_reference_and_coordinates` | Reference MD, metastable states, internal-coordinate checks | seconds | `PROTEIN_MD_GENERATE_REFERENCE=1` generates missing trajectories; otherwise stops with instructions |
| 02 | `02_flow_training_and_diagnostics` | Flow training, baselines, data-size sweep, energy-aware stage | about 2 min, loads cached checkpoints | `PROTEIN_MD_TRAIN=1` retrains everything and rewrites the checkpoints |
| 03 | `03_sampling_reweighting_and_mcmc` | Weights, ESS, populations, ablations, latent MCMC | about 3 min, needs the three checkpoints | none |
| 04 | `04_trajectory_analysis_method_validation` | Analysis code against MDAnalysis on a public test trajectory | about 30 s | none |

Set a switch before starting Jupyter, e.g. `PROTEIN_MD_TRAIN=1 jupyter lab notebooks/`. Each switch prints its value in the
first cells. The outputs stored in the notebooks come from runs with the switches on; cached runs reproduce them because
sampling and evaluation are seeded, apart from bootstrap intervals in notebook 02, which depend on the random state of the
skipped sweep. Cells that load stored artifacts print `PRECOMPUTED {path, sha256}`; a cached notebook 02 prints `CACHED`.

## Command line

```bash
python -m protein_md bg --config configs/alanine_dipeptide/experiment.toml evaluate   # Boltzmann generator
python -m protein_md analyze run --config configs/factor_xa/analysis.toml             # trajectory analysis
python -m protein_md status                                                           # GROMACS stages
python -m protein_md smoke                                                            # installation check
```

See `docs/runbook.md` for the full sequence. `configs/alanine_dipeptide/experiment_4traj.toml` is the 4-trajectory
variant of the data-size comparison; both baselines are in `experiments/alanine_dipeptide/baselines/`.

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
