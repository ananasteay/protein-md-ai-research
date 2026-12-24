# Research Summary

## Objective and motivation

Molecular dynamics can be computationally expensive and time-consuming, especially when sampling rare conformations. I wanted to explore whether Boltzmann generators could offer an alternative by generating molecular configurations directly.

I then explored another application of normalizing flows: selecting representative conformations from existing molecular dynamics trajectories for ensemble docking, which accounts for protein flexibility by using multiple receptor structures.

My hypothesis was that flow-guided selection could recover rare conformations and improve conformational coverage compared with classical selection methods, using the same number of frames.

## 1. Reference MD simulations

I started with alanine dipeptide (22 atoms) because its main conformational states can be studied through two backbone angles, φ and ψ.

Using OpenMM, the Amber ff99SB-ILDN force field and the OBC2 implicit solvent model at 300 K, I generated 14 trajectories of 4 ns each. Twelve were used for training, one for validation and one for testing.

These trajectories served as reference data for model training and evaluation. The rare αL region (φ > 0) accounted for approximately 2% of the frames, with almost all of them coming from a single trajectory.

## 2. Boltzmann generator

The idea of a Boltzmann generator is to sample molecular configurations directly from the Boltzmann distribution:

$$p(x) \propto e^{-U(x)/(k_B T)}$$

I converted Cartesian coordinates into 60 internal coordinates and trained a RealNVP normalizing flow. The model learns an invertible transformation from a simple Gaussian distribution to a more complex distribution of molecular conformations.

Since the learned distribution is only an approximation of the Boltzmann distribution, I applied importance reweighting to correct the contribution of each generated sample.

After reweighting, the backbone-angle distribution agreed with the reference within its estimated uncertainty. However, the effective sample size (ESS) remained low: 1,327 out of 50,000 in the best observed draw and 1.8 to 824 in five other draws. No speed-up over MD was demonstrated.

RealNVP achieved a lower test negative log-likelihood than the Gaussian baseline (−125.8 vs. −113.9). Increasing the number of training trajectories from 4 to 12 improved test likelihood. Energy-based training did not improve sampling efficiency, and latent-space MCMC runs were too short to establish convergence.

## 3. Conformer selection

I wanted to see whether a separate normalizing flow, trained on backbone-angle features, could improve the selection of rare conformations compared with clustering-based methods.

I compared seven selection methods: flow-guided selection, flow k-center, PCA + K-means, GMM, farthest-point sampling, KDE and random selection. Each method selected five frames from 320 pools in which 2% of frames were αL (φ > 0). The evaluation protocol was fixed before the confirmatory experiment.

Flow-guided selection recovered at least one αL frame in 21.3% of pools, compared with 10.3% for random selection, 74.1% for flow k-center, 74.4% for GMM and 99.7–100% for the best classical methods.

On alanine dipeptide, the hypothesis was not supported.

## 4. Factor Xa

I extended the study to human Factor Xa (PDB 1FJS), a protein involved in blood coagulation and an established target for drug discovery.

I prepared an apo model by removing the inhibitor while retaining the structural Ca²⁺ ion, using GROMACS, CHARMM27, explicit TIP3P water and 0.15 M NaCl.

After correcting an initial topology error involving eight missing disulfide bonds, I performed energy minimization, NVT/NPT equilibration and three 10 ns simulations with a time step of 2 fs, starting from the same structure with different velocities.

I evaluated conformer selection using a binding pocket defined by 19 residues. Conformations were selected from two replicas and evaluated against the third using RMSD, with each replica held out in turn.

For ensemble sizes of 3, 5 and 8 frames, the best selection methods reduced pocket RMSD by 3.6%, 3.5% and 1.7%, respectively, compared with random selection. The predefined 10% threshold was not reached, and flow-guided selection showed no advantage over random selection.

## 5. Conclusion and next steps

The Boltzmann generator reproduced the reference backbone-angle distribution within its estimated uncertainty after reweighting, but sampling efficiency remained low.

The conformer selection results did not support my hypothesis. On alanine dipeptide, flow-guided selection performed better than random selection but substantially worse than classical methods. On Factor Xa, it showed no advantage over random selection.

The main limitations were that almost all rare αL conformations came from a single trajectory and that the three Factor Xa simulations showed limited conformational diversity.

Ensemble docking has not yet been performed. My next step would be to explore more diverse sampling and evaluate its effect on docking performance.

Repository: https://github.com/ananasteay/protein-md-ai-research. The analyses are in notebooks 00–12.
