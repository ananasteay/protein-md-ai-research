# Runbook

## Environments

```bash
conda env create -f environment.yml        # md-research: GROMACS pipeline and trajectory analysis
conda env create -f environment-bg.yml     # bg-research: Boltzmann generator, notebooks
```

Both install the package in editable mode. After activating an environment, `python -m protein_md smoke` checks it in about 10 s (no cached artifacts needed) and `python -m unittest discover -s tests` runs the unit tests. Setup commands and artifact handling are in the top-level `README.md`.

## Factor Xa (md-research, native macOS)

```bash
conda activate md-research
python -m protein_md env                   # gmx version, hardware, git state
python -m protein_md verify-inputs         # source PDB and mdp hashes against experiments/factor_xa/manifest.json
python -m protein_md prepare               # results/factor_xa/system/ (git-ignored; check system.json)
```

Before running, resolve the open decisions in `docs/factor_xa_preparation.md`: edit `[system.histidine]` and
`[system.hetatm]` in `configs/factor_xa/protocol.toml`, rerun `prepare --force` if anything changed, then set
`approved = true` in `[system]`.

```bash
python -m protein_md run em --ntomp 4
python -m protein_md benchmark             # experiments/factor_xa/benchmarks/*.json
python -m protein_md run nvt               # uses the best benchmarked ntomp
python -m protein_md run npt
python -m protein_md run md
python -m protein_md status
```

An interrupted run resumes when the same command is repeated. Changed inputs make the command refuse; `--restart`
renames the old stage directory to `<stage>.attempt-<timestamp>` and never deletes it. Each stage writes a run record to
`experiments/factor_xa/runs/`.

```bash
python -m protein_md analyze run --config configs/factor_xa/analysis.toml
python -m protein_md analyze thermo results/factor_xa/md/md.edr --terms Potential Temperature Pressure Density
```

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
