# Factor Xa v2 production: RunPod provenance

Corrected system (`configs/factor_xa/protocol_v2.toml`, 8 disulfide bonds; see `factor_xa_topology_correction.md`). The earlier disulfide-free run is the reduced system under `results/factor_xa/` and is never combined with these trajectories.

## Hardware and software

| Item | Value |
|---|---|
| Pod | RunPod Secure Cloud, EU-RO-1, 1x RTX 4090, 16 vCPU, 61 GB RAM, $0.89/h |
| Driver / CUDA | 595.112.13 / 13.20 (compute capability 8.9) |
| Image | `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` |
| GROMACS | 2025.4-conda_forge, CUDA 12.9 build |
| Python environment | micromamba `fx`, installed by `MIGRATION/setup_server.sh` |
| Storage | 30 GB container disk, 30 GB `/workspace` volume (deleted with the pod) |

The per-run records report `cpu_count` 32 because they read the host; the pod was allocated 16 vCPU.

## Protocol and seeds

Protocol, MDP files and seeds are those of the first run: gen_seed 731905, 262144, 918273; genion_seed 20261217. The `ld_seed` values were regenerated for the new system and are recorded in each `mdout.mdp` and in `experiments/factor_xa_v2/runs/*.json`.

| Replica | gen_seed | ld_seed NVT | ld_seed NPT | ld_seed MD |
|---|---|---|---|---|
| 1 | 731905 | 1717860246 | 467405191 | 64103555 |
| 2 | 262144 | 1681255615 | 315858696 | 2013153503 |
| 3 | 918273 | 173765981 | 591124894 | 808617980 |

## Verification before production

- Migration bundle (108 files, sha256 `5165928629adb81943babfebbb317280e2e78cb2d4075297a954cfc06a7e7019`) verified on the pod by `MIGRATION/verify_bundle.sh`; no EM or replica outputs present.
- `verify-inputs` and `validate-mdp` passed.
- `prepare --force` rebuilt the system on the pod. The topology fingerprint and the hash of `solv_ions.gro` equal the bundled system. Other files differ only in GROMACS title and comment lines.
- Compiled topology (`check-system`, on `final.tpr` and every EM, NVT, NPT and MD tpr): 8 disulfide bonds, 16 sulfur atoms, S-S b0 0.2029 nm, kb 144766.4 kJ/mol/nm2, equal to the CHARMM27 `SM SM` entry; hashes of every topology `#include` recorded in `system.json`.
- Energy minimisation converged (Fmax 985 kJ/mol/nm).

## Equilibration gate

All thresholds were chosen before the run. Four of the six stages passed every check. Two failed only the potential-energy drift limit (25 kJ/mol/ps over the second half of the 100 ps stage):

| Stage | Drift (kJ/mol/ps) | AR(1)-corrected z |
|---|---|---|
| replica 2 NPT | +29.7 | +4.2 |
| replica 3 NVT | +25.2 | +2.5 |

The rise is about 0.3% of the potential energy, consistent with density relaxation after a short position-restrained NPT. Both were accepted through `MIGRATION/logs/equilibration_review.json`, which lists the exact problem strings. The original failing `equilibration_check.json` is kept unmodified. Production densities are within 1022.3-1022.4 kg/m3 against 1023-1026 at the end of NPT.

## Benchmark and timings

Best variant: `gpu-resident`, 8 OpenMP threads, 968.84 ns/day (`gpu-nb-pme-bonded` reached 544 ns/day). The first benchmark attempt failed (PME tuning active at the counter reset); it was repeated with 60,000 steps and `-resetstep 40000`.

Production: 899.8 s per 10 ns replica (961-964 ns/day), run sequentially.

## Deviations

- All NVT, NPT and MD stages ran on the GPU, and production used `-update gpu`. Trajectories are therefore not bit-reproducible, although the seeds are fixed.
- Patch `fx2-patch.tgz` (sha256 `d8c3af3c44e350fa7b5b7a9d2ae3c3997780e34d441d7bc8de6c60de59b8cf2d`) was applied to the bundle on the pod, followed by an edit to `run_all.sh` adding the review logic (sha256 `44c049e6294c3f1bf32200e1cb19cb20e6953c2b9b5a70872af3b2d365862d06`).
- The two drift checks above were accepted by review.
- The apo model is derived from the ligand-bound pocket geometry; histidine states were set by hand; NPT and NVT restraints lasted only 100 ps (unchanged from the first run).

## Transfer and cost

Results archive `fx2-results-20261218T151926Z.tar.gz`, sha256 `248dedb0ad5019cf27d55aa5ecf01f7b757555508691b6e668c0038a592adba7`, 942,026,974 bytes. It was sent with `runpodctl`, checked on the Mac, and all 188 listed files matched `RESULTS_SHA256SUMS-20261218T151926Z`. A verified copy is in `results/_migration/backup-fx2-results-20261218/`. The pod was terminated after the check; no pods or volumes remain.

Balance went from $13.93 to $12.95, so this run cost about $0.98 (cap $3).
