# G1 pilot review (Stage A, controlled rare-state resampling)

Status: **for review. G1 is not closed, the protocol is not frozen, the confirmatory run has not started.** Everything below
comes from the Linux sandbox (2 cores), 20 pools, k = 5, 500-frame pools of real alanine-dipeptide frames, held-out set =
the dev trajectory only (it contains no alpha_L frame). The test trajectory was not read (`test_trajectory_read: false` in
every manifest). Pilot seeds 710000 to 710019, 2 flow seeds averaged within a pool. Rows: `results/conformer_selection/pilot*`
(git-ignored); tables: `results/conformer_selection/pilot_report/report.json`.

## 1. Results: CRR recall (share of pools whose 5 selected frames include at least one alpha_L frame)

Random selection has an exact expected recall (hypergeometric): 0.049 at p = 1 %, 0.096 at 2 %, 0.227 at 5 %.

| selector | F-tor 1 % | F-tor 2 % | F-tor 5 % | F-dist 1 % | F-dist 2 % | F-dist 5 % |
|---|---|---|---|---|---|---|
| random | 0.050 | 0.150 | 0.250 | 0.050 | 0.150 | 0.250 |
| PCA + K-means | 0.550 | 1.000 | 1.000 | 0.000 | 0.050 | 0.100 |
| farthest-point | 1.000 | 1.000 | 1.000 | 0.350 | 0.750 | 0.850 |
| GMM (BIC) | 0.450 | 0.700 | 0.850 | 0.150 | 0.250 | 0.650 |
| KDE inverse-density | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.100 |
| flow-guided | 0.125 | 0.125 | 0.250 | 0.075 | 0.075 | 0.225 |
| flow k-center (secondary) | 0.700 | 0.675 | 0.825 | 0.100 | 0.175 | 0.300 |

(Random rows are identical across features because the pool and the seed are the same; the observed 0.15 against the exact
0.096 at 2 % is within sampling error of 20 pools.)

### Primary cell (p = 2 %, F-tor): planned contrasts, paired bootstrap over pools (10,000), Holm over three

| contrast (recall difference) | mean | 95 % CI | Holm p |
|---|---|---|---|
| flow-guided minus PCA + K-means | -0.875 | [-0.95, -0.78] | 0.0006 |
| flow-guided minus GMM | -0.575 | [-0.78, -0.35] | 0.0006 |
| flow-guided minus farthest-point | -0.875 | [-0.95, -0.78] | 0.0006 |
| exploratory: flow-guided minus random | -0.025 | [-0.20, 0.15] | not tested |

The same ordering holds at 1 % and 5 % for F-tor. The hypothesis in the methodology ("flow-guided beats GMM and
farthest-point") is not supported in the pilot: flow-guided is indistinguishable from random selection and well below
every classical selector. Flow-guided here is k-means++ seeding in latent space, a stochastic D^2 draw; with k = 5 and a 2 %
basin it behaves like a weighted random draw. The greedy secondary variant (flow k-center) recovers 0.68 but remains
below farthest-point, KDE and PCA + K-means.

### Is p = 2 % a usable primary cell?

Yes. The protocol permits moving the primary p only if all selectors sit at the floor or ceiling. At F-tor 2 %, three
selectors are at the ceiling (farthest-point, KDE, PCA + K-means), none at the floor, and flow-guided, random, GMM and
flow k-center are in between; the metric ranks selectors. **p stays 2 %.** A caveat: with three selectors at 1.0 the
contrasts against them have SD equal to the flow's own SD, so they say little about those baselines' relative order.

### F-dist (45 heavy-atom pairwise distances) next to F-tor

F-dist lowers recall for every selector except random and flow-guided (paired F-dist minus F-tor at 2 %: PCA + K-means
-0.95 [-1.0, -0.85], KDE -1.00, GMM -0.45 [-0.75, -0.15], farthest-point -0.25 [-0.45, -0.05], flow-guided -0.05
[-0.17, 0.10]). The 45 distances of the 10 heavy atoms of a 22-atom molecule are strongly collinear (a few
slow torsions dominate their variation; intrinsic dimension not measured), 500 frames in 45 dimensions is a small sample, and the
alpha_L frames are not isolated in the standardised space (explanation not tested). The feature flow overfits there: mean
training NLL -4.2 to -4.6 against held-out NLL 41 to 43 (F-tor: 2.0 to 2.1 against 2.2 to 2.3, a small gap). F-dist is therefore a
poor test of density-guided selection on this system, for all selectors and for the flow in particular. No flow setting was
tuned (D8).

## 2. Statistical precision of the planned pool count

Recall is binary per selection, so paired differences have SD 0.30 to 0.61 across non-degenerate contrasts (median 0.48).

| | 20 pools (pilot) | 100 | 200 (current `max_pools`) | 320 |
|---|---|---|---|---|
| CI half-width at SD 0.55 | 0.24 | 0.11 | 0.076 | 0.060 |

The pilot cannot show equivalence to any margin below about 0.25; its CI for flow-guided minus random is [-0.20, 0.15].
200 pools resolve a difference of about 0.08 against a nonzero effect, which is enough for the large contrasts seen
(0.58 to 0.88) but not for an equivalence claim at a practically meaningful margin (next section).

Not captured by these numbers: **all alpha_L frames come from reference trajectory 2** (trajectory 7 adds one frame),
and the frames inside one pool are autocorrelated (D1). Resampling pools therefore estimates variation over which frames
of one trajectory were drawn, not over independent alpha_L excursions. The intervals are optimistic about generalisation
to a new simulation, and no pool count removes this. A new alpha_L-rich trajectory would.

## 3. Proposed equivalence margin

**Proposal: +-0.10 absolute CRR recall** (95 % CI of the paired difference inside (-0.10, +0.10)).
Justification, independent of the flow's results:
- Practical scale: at p = 2 %, k = 5, choosing frames at random already captures an alpha_L frame in 9.6 % of pools. A
  difference smaller than that is smaller than the baseline hit rate and corresponds to under one pool in ten, which is
  not a practical difference for choosing receptor conformers.
- Variability: with SD 0.55 (upper-middle of the pilot range) an equivalence claim at +-0.10 needs 318 pools for 80 %
  power at zero true difference (SD 0.50: 263; SD 0.60: 379). At +-0.15 it needs 142 (117 to 169); at +-0.20, 80.
- Power at SD 0.55 for +-0.10: 0.46 at 200 pools, 0.77 at 300, 0.91 at 400.

Where equivalence matters: only for contrasts where the flow is not clearly inferior. The pilot shows flow-guided far below the
three planned comparators, so equivalence to them is not expected; the informative question is flow-guided against random
(is there any gain?), which is not among the three planned contrasts.

## 4. Recommended confirmatory protocol (proposal; nothing frozen)

1. **Primary cell:** k = 5, p = 2 %, F-tor, dev trajectory held out for coverage; the test trajectory is read once by
   `final`, after the freeze. Primary metric unchanged: CRR recall. Selectors unchanged.
2. **Pools:** raise the primary cell from 200 to 320 pools (equivalence at +-0.10, 80 % power at SD 0.55), 5 flow seeds
   averaged within pool as already specified. Secondary cells (p = 1 and 5 %; k = 3 and 8; F-dist) at 100 pools,
   descriptive only, no equivalence claims. If compute forces the 200-pool cap, state in the protocol that equivalence is
   claimed at +-0.15 only.
3. **Contrasts:** the three planned (Holm over three, unchanged). Add flow-guided minus random as a fourth declared
   contrast with its own equivalence test at +-0.10 (this is a protocol addition, for your decision, and Holm would then
   run over four).
4. **F-dist:** keep as a secondary representation with the stated limitation (collinear distance space, flow
   overfits); do not use it for the primary claim.
5. **Interpretation rule, fixed in advance:** the positive criterion in the methodology (flow-guided beats GMM and
   farthest-point) is evaluated as written; a pilot-like outcome is reported as a negative result, not rescued by the
   secondary k-center variant.
6. **Seeds:** confirmatory seed base 810000, disjoint from 710000 (checked by `selection.config.load`).
7. **Cost:** about 45 s per pool of the primary cell on one sandbox core (estimate from the pilot's 24 s per pool-feature at 2 flow
   seeds scaled to 5); 320 pools on 2 cores is about 2 hours.
8. **Open (not done):** a robustness analysis that splits the alpha_L frames of trajectory 2 by time into two halves, builds
   pools from each half and checks that recall is stable; it needs pool-builder support and is proposed for
   the confirmatory run's pre-registration, not yet implemented.

## 5. Exploratory analyses run (all labelled exploratory)

Flow-guided versus random, KDE, flow k-center; GMM and PCA + K-means versus random; paired F-dist minus F-tor per
selector; floor/ceiling check; random-selection expectation; held-out NLL of the feature flow per feature set; power and
pool-count arithmetic (`selection/design.py`). No selector, metric or flow setting was changed after seeing results.

## 6. Limitations

One molecule, one trajectory carrying the rare state, 20 pools, k = 5, sandbox-only (no native run), single pilot seed
set. Selection recall is a proxy for receptor-ensemble usefulness in docking; nothing here is evidence about docking,
binding affinity, drug discovery or equilibrium populations.
