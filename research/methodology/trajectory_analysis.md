# Trajectory analysis and conformation selection

Entry point: `python -m protein_md analyze run` (configs: `configs/factor_xa/analysis.toml` for the first run, `analysis_v2.toml` for the corrected system), plus `analyze thermo` for GROMACS energy terms. Code: `src/protein_md/analysis/`.

## Pipeline

1. Load the production trajectory, rename CHARMM histidine variants (HSD/HSE/HSP) to `HIS` so mdtraj's protein selection covers them.
2. Make molecules whole around the protein chains (`image_molecules`) and superpose every frame on frame 0 using backbone atoms.
3. Diagnostics: backbone RMSD to the first frame, C-alpha RMSF about the iteratively fitted mean structure, mass-weighted radius of gyration, φ/ψ, residue contact frequencies, hydrogen bonds.
4. Features and selection (below), PDB export of real frames, figures, `analysis.json` with input hashes, frame counts and git state.

## Definitions

- **Contacts:** closest-heavy-atom distance < 0.45 nm between residues at least 3 apart in sequence.
- **Hydrogen bonds:** Baker–Hubbard-style geometry. H···A < 0.25 nm and D–H···A > 120°, donors and acceptors N/O, pairs inside one residue excluded, waters excluded.
- **Pocket residues:** residues with any heavy atom within 0.5 nm of any heavy atom of the crystallographic ligand (1FJS, Z34), taken in the crystal structure and mapped to the simulated protein by residue order and name. The mapping fails loudly on a mismatch. The simulated system is apo; the ligand is used only to define the residue set.
- **Global features:** superposed C-alpha Cartesian coordinates. **Pocket features:** C-alpha and closest-heavy-atom pair distances among pocket residues plus the pocket C-alpha radius of gyration.

## Selection protocol

- The trajectory is split into temporally separated blocks: the first `dev_fraction` of frames is the development set, the rest is held out.
- Standardisation and PCA are fitted on development frames only.
- K-means in PCA space; each cluster is represented by the real frame nearest its centroid, so representatives are physically valid structures.
- Baseline: `n_random` reproducible random draws of the same number of frames.
- Metric: mean C-alpha RMSD of every held-out frame to its closest representative ("coverage"; lower is better). Stability: mean pairwise adjusted Rand index over K-means seeds. Runtime is recorded.
- The output reports where each strategy falls within the random-draw distribution. It does not claim improved docking performance; that needs a docking benchmark.

## Validation

Unit and cross-validation tests are in `tests/test_analysis.py`. They check rigid-motion invariance, known RMSF of isotropic noise, hydrogen-bond geometry, closest-atom contact distances, pocket selection by distance, periodic-boundary handling, selection reproducibility and the embedding being fitted on development data only.

Optional cross-validation against MDAnalysis on the public AdK test trajectory from `MDAnalysisTests` (GPL data, not redistributed; `pip install MDAnalysisTests`): RMSF agrees with MDAnalysis and its stored reference array to 1e-4 Å, φ/ψ agree with the stored Ramachandran reference to 0.01°, RMSD to 0.02 Å, radius of gyration (unit masses) to 1e-3 Å, and backbone hydrogen bonds match as sets.

The end-to-end run on the AdK DIMS test trajectory exercises the pipeline only. That trajectory is a non-equilibrium targeted-dynamics path, the pocket there is a stand-in residue set, and nothing computed from it is a research result.

## Limitations

- Short single trajectories cannot resolve metastable states or equilibrium populations; PCA/K-means clusters describe the sampled region only.
- A held-out block from the same trajectory is not an independent replica.
- C-alpha RMSD coverage is a structural proxy, not a measure of docking relevance.
