# Runbook

## Environments

```bash
conda env create -f environment.yml        # md-research: GROMACS pipeline and trajectory analysis
conda env create -f environment-bg.yml     # bg-research: Boltzmann generator, notebooks
```

Both install the package in editable mode. After activating an environment, `python -m protein_md smoke` checks it in about 10 s (no cached artifacts needed) and `python -m unittest discover -s tests` runs the unit tests. Setup commands and artifact handling are in the top-level `README.md`.

## Factor Xa (md-research)

Use `--protocol configs/factor_xa/protocol_v2.toml` for the corrected system (8 disulfide bonds; results in `results/factor_xa_v2/`); the default `protocol.toml` is the superseded first run and its stages cannot be started. The command sequence and checks of the first run are in `docs/factor_xa_execution_plan.md`, the scientific reasoning in `docs/factor_xa_preparation.md`, the GPU run in `docs/factor_xa_runpod_provenance.md`. CLI summary (`python -m protein_md ...`):

| Command | Purpose |
|---|---|
| `env`, `verify-inputs [--update]`, `validate-mdp`, `check-groups` | provenance, input and protocol hashes, MDP audit, thermostat groups of the built system |
| `prepare [--force]` | build the system (seeded `genion`, group and Ca2+ shell checks) |
| `run em` | shared minimisation |
| `benchmark --stage nvt` | choose `--ntomp` after `em` |
| `run {nvt,npt,md} --replica N [--length-ns X]` | per-replica stages; `md` length is set here |
| `status [--replica N]` | stage state per replica |
| `analyze {run,ca-site,thermo} [--replica N]` | trajectory analysis, Ca2+ coordination, energy terms |

`run` refuses while `[system].approved` is false. An interrupted run resumes when the same command is repeated; changed inputs make it refuse, and `--restart`
renames the old stage directory to `<stage>.attempt-<timestamp>` without deleting it. Replicas live in `results/<run>/replicas/rNN/` (`factor_xa` or `factor_xa_v2`); seeds are recorded
in `replica.json` and every run record in `experiments/<run>/runs/`. Analysis: `analyze --config configs/factor_xa/analysis_v2.toml --replica N run`; Stage B: `configs/factor_xa/stage_b.toml` (notebook 12).

## Alanine dipeptide (bg-research)

```bash
CFG=configs/alanine_dipeptide/experiment.toml
python -m protein_md bg --config $CFG reference --indices 0 1 2 3 4 5 6    # run several processes in parallel, one thread each
python -m protein_md bg --config $CFG train --stages nll
python -m protein_md bg --config $CFG train --stages mixed --name mixed_kl10.0 --kl-weight 10
python -m protein_md bg --config $CFG evaluate
python -m protein_md bg --config $CFG mcmc --model realnvp_nll
```

14 reference trajectories (12 train, 1 dev, 1 test). One trajectory (100 ps equilibration, 4 ns production) took about 8.4 min on one Linux CPU core.
`experiment_4traj.toml` is the 4-trajectory variant for the data-size comparison and shares the reference directory.
Every stage is resumable. Outputs go to `results/alanine_dipeptide/{reference,train,evaluation}`; check
`effective_sample_size`, `js_divergence` and the reference noise floor in `evaluation.json` before reading a figure.
The same steps, with inline figures, are in `notebooks/`.

## Conformer-selection study (bg-research)

The protocol is `configs/conformer_selection/protocol.toml` (`status = "frozen"`); decision rules, deviations and the freeze record are in `experiments/conformer_selection/`.

```bash
python -m protein_md.selection verify                 # hashes of protocol, sources and train/dev inputs; exit 1 on any drift
python -m protein_md.selection confirmatory --plan    # cells, jobs and time estimate; runs nothing
python -m protein_md.selection analyze                # pre-specified analysis of a finished run
```

`confirmatory` (without `--plan`) refuses unless the protocol is frozen and nothing hashed has changed; the freeze record is already written and `freeze` is not to be repeated. The test trajectory is never read. The stored confirmatory baseline in `experiments/conformer_selection/confirmatory/` is what notebook 09 reads; raw rows go to the git-ignored `results/conformer_selection/`.
