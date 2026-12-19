# Stage A confirmatory protocol (controlled rare-state resampling)

**Status: FROZEN on 2026-12-17, after the design below was approved by the user (21:21 Kyiv) and the pre-freeze checks of
section 9 passed.** The exact moment and the SHA-256 of this document, `protocol.toml`, every source file, the seeds and the
input trajectories are in `freeze_record.json`. The confirmatory run is allowed to start only if those hashes still match, and
they are checked again when it ends. **The test trajectory is not read by this protocol** (see D13 in `deviations.md`: its
alpha_L *count*, zero, was known from the design-phase tally). Machine-readable form: `configs/conformer_selection/protocol.toml`.
Pilot evidence: `g1_pilot_review.md`, notebooks 07 and 08. Every deviation: `deviations.md` (D1 to D18).

## 1. Question and hypotheses

Does selecting receptor conformers by a normalizing-flow latent space (flow-guided: k-means++ seeding in the flow's latent
space, snapped to the nearest real pool frame) recover a rare conformational state more often than other selectors, at an
equal budget of k frames, on controlled rare-state resampling pools of the alanine dipeptide reference?

| id | claim | origin |
|---|---|---|
| H1 | flow-guided has higher CRR recall than GMM | methodology, pre-pilot |
| H2 | flow-guided has higher CRR recall than farthest-point | methodology, pre-pilot |
| H3 | flow-guided is not worse than PCA + K-means by more than the margin | methodology, pre-pilot ("not worse than PCA + K-means") |
| H4 | flow-guided differs from random selection (superiority, inferiority or equivalence) | **post-pilot** (D9) |

H1 and H2 must hold at the primary k and at least one other k ("at least 2 of 3 k"); H3 at the primary k. The pilot gives
no support to H1 to H3 (section 7). That is stated here so the confirmatory run cannot be read as rescuing them.

## 2. Design (what is frozen)

- **System and data.** Alanine dipeptide reference trajectories (`configs/alanine_dipeptide/experiment.toml`); 12 training
  trajectories supply pool frames; the dev trajectory (4) is the held-out set for coverage during the run. Pools: 500 real
  frames, exactly round(p x 500) alpha_L frames, non-alpha_L frames thinned with stride 71, alpha_L frames not thinned (D1).
- **Selectors (unchanged since the pilot, no tuning):** random; PCA + K-means; farthest-point; GMM (BIC); KDE inverse-density;
  flow-guided. Secondary: flow k-center. Flow: RealNVP, 6 layers, hidden 64, 300 epochs, lr 2e-3, weight decay 1e-5, batch 256,
  float64, fixed budget, no early stopping (D3). **The flow architecture and training budget are not tuned to the pilot.**
- **Primary metric:** CRR recall = 1 if the k selected frames contain at least one alpha_L frame, averaged over the 5 flow
  seeds inside a pool; the pool is the unit of analysis. Secondary metrics: coverage RMSD (mean, 95th percentile), feature
  coverage, basin hits.
- **Cells.** Primary: F-tor, p = 2 %, k = 5, **320 pools**, k in {3, 8} computed on the same pools. Descriptive grid: F-tor and F-dist x
  p in {0.5, 1, 2, 5} % x k in {3, 5, 8} (the primary cell excluded) at **100 pools**. F-dist is retained as a secondary
  representation. Seeds: pool i uses 810000 + i; flow fit j of pool seed s uses 100 s + j; disjoint from the pilot seeds (710000 to 710019).
- **Held-out coverage on the test trajectory** is computed once, by a separate `final` step, only for the frozen selections and
  only as a secondary endpoint. **`final` is not implemented yet** and is part of the freeze review (section 9).

## 3. Decision rules (normative; implemented in `confirmatory.analyze`, tested on synthetic truths)

**Data.** For each pool j (j = 1..n) and selector s, r(s, j) in [0, 1] is CRR recall: the mean over the 5 flow seeds of the 0/1 hit
(flow-based selectors), or the single 0/1 hit (the others). Contrast d_j = r(flow_guided, j) - r(b, j) on the same pool (paired).

**R1 Estimate and interval.** Mean difference dbar over pools. 95 % CI: the 2.5th and 97.5th percentiles (linear interpolation) of
B = 10,000 bootstrap means obtained by resampling the n pool indices with replacement, `default_rng(0)`; the same index matrix is used
for every contrast of a cell, so the four contrasts share one joint paired bootstrap. The pool is the unit; flow seeds are not resampled.

**R2 p-value.** p = min{1, 2 min[(#{dbar* <= 0} + 1) / (B + 1), (#{dbar* >= 0} + 1) / (B + 1)]}; the smallest attainable value is about 2e-4.

**R3 Multiplicity.** Holm step-down over the four contrasts (PCA + K-means, GMM, farthest-point, random) of one cell: sort p ascending,
p_adj(i) = min{1, max over l <= i of (4 - l + 1) p(l)}. A contrast is **"flow higher"** if p_adj < 0.05 and dbar > 0, **"flow lower"** if
p_adj < 0.05 and dbar < 0, otherwise **"no difference detected"**. Families are formed separately for k = 5 (primary), k = 3 and k = 8.

**R4 Positive result (Stage A).** All of: (a) at k = 5, flow-guided is "flow higher" than GMM **and** than farthest-point (H1, H2);
(b) at **at least one** of k = 3 and k = 8 the same two verdicts hold in that k's own Holm family (the secondary-k criterion; no other
claim is made from k = 3 or 8); (c) at k = 5 the lower 95 % limit of flow minus PCA + K-means exceeds -0.10 (H3, non-inferiority).
Anything else is **not positive** and is reported with every interval. Because (b) and (c) are extra conditions on top of (a), the
chance of a false positive is at most that of (a), which Holm bounds by 0.05 (conditional on the trajectories, R9).

**R5 Equivalence (flow-guided vs random, k = 5 only).** "Practically equivalent" iff the whole 95 % CI lies in (-0.10, +0.10). This is
CI inclusion, equivalent to two one-sided tests each at 2.5 %, so it is more conservative than TOST at 5 %. "Flow lower" if the upper limit
is below -0.10; "flow higher" if the lower limit is above +0.10; otherwise **"inconclusive"**. One pre-specified claim, outside the Holm
family. It can coexist with a Holm verdict of "flow higher/lower" for the same contrast (a real but small difference); both are reported.
The margin is a decision rule, not an estimate: the CI is always reported.

**R6 Margin-free quantities, always reported with R5.** The smallest margin at which equivalence would have been declared,
max(|lower|, |upper|); the recall of random and of flow-guided; flow-guided recall at the CI upper limit as a multiple of random recall;
whether the lower margin exceeds random recall (section 5). Margins 0.05 and 0.15 are reported as sensitivity checks and never decide.

**R7 Design check.** The observed SD of flow minus random, the achieved CI half-width and the equivalence power at that SD.

**R8 Descriptive grid.** Both feature sets, p in {0.5, 1, 2, 5} %, k in {3, 5, 8}, 100 pools each (the primary cell excluded): means, paired
differences, bootstrap CIs, **no adjustment and no claims**. F-dist is secondary: results on it never rescue or overturn R4 or R5.

**R9 Scope.** Every statement from R1 to R8 is conditional on the reference trajectories (section 6). `analysis.json` carries the scope text.

**R10 Completeness.** If a cell lacks any of its pools or a job fails, the run is reported as incomplete; no pool is replaced or re-seeded.

**R11 No analysis after seeing results.** The analysis code is hashed in the freeze record. Anything beyond R1 to R9 is labelled *post hoc*,
sits in a separate section of the results notebook, and never replaces an R1 to R9 output. The protocol, selectors, flow settings and
metric are not changed after the run; a change is a new protocol version.

## 4. Multiple comparisons

Four declared contrasts in one Holm family at k = 5. The consistency k have their own families of four, used for one yes/no
input to the positive criterion, not for separate claims. The descriptive grid and the pilot are outside any family. Equivalence
is a separate single claim. Simulation under a global null (n = 320, 400 studies): any false rejection 0.147 unadjusted, 0.03 with Holm.

## 5. The equivalence margin delta = 0.10 and what "equivalent" can and cannot mean

delta = 0.10 is retained. Chance-level recall alone does not make it meaningful, so the argument rests on five separate points, none of
which uses statistical power, and the limits are stated as plainly as the support.

1. **Operational unit.** CRR recall is the probability that one ensemble build contains the rare conformer. A difference of 0.10 is one build
   in ten. The question the margin asks is the practical one: would a user pay the cost of fitting a density model per ensemble (seconds to
   minutes) to gain at most one additional successful build in ten over a free random pick? A gain below that is declared not worth acting on.
   This is a judgement about practical relevance, made before any variance or result was used. It is not derived from a docking outcome.
2. **Scale of the effects this study can separate.** The pilot (exploratory) places the selectors on a scale of 0.05 (random, at p = 1 %) to
   1.00; at the primary cell the gaps between selector groups are 0.55 (random 0.15 to GMM 0.70) and 0.30 (GMM to the ceiling), and
   flow-guided differed from GMM by -0.575. delta is about one sixth of the smallest of those gaps. "Equivalent" therefore means
   "indistinguishable from random at a resolution much finer than the differences that separate established selectors". The pilot supports
   this scale but did not set delta, and no flow-guided result was used.
3. **Concession on the ratio scale.** At p = 2 %, k = 5 random recall is 0.0965 (exact hypergeometric; 0.059 at k = 3, 0.150 at k = 8). A recall of
   0.0965 + 0.10 is about twice chance. **An "equivalent" verdict therefore does not exclude a doubling of the hit rate over chance;** it excludes
   gains of 0.10 or more in absolute recall. For that reason every equivalence statement must quote the flow-guided recall at the upper CI limit
   as a multiple of random recall (R6). A ratio margin would be the stricter choice at low prevalence; it was not adopted because the absolute
   scale is the one on which pools succeed or fail, and the alternative is reported anyway.
4. **The lower half of the interval is nearly vacuous at p = 2 %.** Recall cannot fall below 0, and random already sits at 0.0965, so -0.10 covers
   essentially every value below chance. The informative content of "equivalent" is the upper bound (flow-guided gains less than 0.10); the lower
   bound only requires that flow-guided is not at zero. The analysis reports both halves (`not_higher_than_margin`, `not_lower_than_margin`).
5. **Resolution check (a floor, not a justification).** A margin can be tested only if it is wider than the CI half-width the design can reach:
   about 0.055 at 320 pools and SD 0.50. delta = 0.05 would be unreachable at any planned pool count; 0.10 is reachable. This check excludes
   smaller margins; it does not choose 0.10 over 0.15 or 0.20.

What the margin is **not**: it is a convention on a proxy metric of one toy system. How recall maps to docking enrichment is the subject of Stage C,
which may need its own margin. The margin is not tuned to any result and is not widened if fewer pools are run (the consequence of fewer pools
is "inconclusive"). Readers who prefer another margin can read it off: R6 reports the smallest margin at which equivalence would hold.

Power is a consequence of this margin, not its reason: with the planning SD 0.55, 80 % power needs 318 pools (263 at SD 0.50, 379 at 0.60). If
flow-guided stays near chance as in the pilot the SD of flow minus random is about 0.41 to 0.48 and 177 to 243 pools suffice, so 320 is conservative.

## 6. Scope of inference: resampling pools does not create independent trajectories

The alpha_L frames available to every pool are **one continuous excursion of 1,204 frames in trajectory 2 plus two single-frame
visits** (trajectory 2 at frame 1949, trajectory 7 at frame 848); at the thinning stride that is worth about 17 autocorrelation-independent
frames. Different pools contain different alpha_L frames, so the pool bootstrap measures real Monte-Carlo variation, but only over draws
from this one fixed population of frames. It is **not** variation over independent molecular trajectories or independent alpha_L events.

Consequences, binding on every report:
- All confirmatory intervals are **conditional on these reference trajectories**. 320 pools reduce the Monte-Carlo error over pool draws; they add no independent alpha_L information.
- Allowed wording: "on pools built from these trajectories, selector a recovered alpha_L more often than b by x (95 % CI ...)".
- Not allowed: statements about new simulations, other molecules, other alpha_L pathways, populations or equilibrium, binding, docking performance or acceleration.
- If a between-trajectory standard deviation tau of recall differences exists, the pool-level 95 % CI covers the population difference with probability
  2 Phi(1.96 se / sqrt(tau^2 + se^2)) - 1, which falls as n grows (notebook 08, section 4: 0.44 at tau = 0.10 and n = 320). tau cannot be estimated from one excursion.
- The confirmatory run is **not an independent replication of the pilot**: both draw pools from the same trajectories. It is a larger sample of pool draws.
- **Audit (2026-12-17).** The protocol, deviations log, pilot review, README, protocol.toml and notebooks 07 and 08 were searched for the words
  independent, replicate, population, generalis(z)e, equilibrium, accelerate, speed-up, binding and docking. Every occurrence is either this
  conditional statement, a negated claim, or about a different stage (cluster bootstrap over ligands in Stage C; independent replicas required for
  Stage B). No sentence presents resampled pools as independent simulations. In code, `confirmatory.SCOPE` is written into every `analysis.json`
  and a test checks its wording; the run manifest records the alpha_L visits and their independent-frame equivalent.
- Remedies, none included here: optional extension E1 (new independent alpha_L data) and a robustness analysis that splits the excursion in time; neither is implemented.

## 7. Exploratory pilot findings, kept apart from confirmatory claims

All are EXPLORATORY: 20 pools, 2 flow seeds, k = 5, dev trajectory, Linux sandbox, one seed set.

| finding | value | status |
|---|---|---|
| random recall equals exact chance | 0.05 / 0.15 / 0.25 against 0.049 / 0.096 / 0.227 at p = 1 / 2 / 5 % | consistency check of the construction |
| p = 2 % is a usable primary cell | 3 selectors at the ceiling, none all-extreme | decided by the pre-specified rule |
| flow-guided vs PCA + K-means, GMM, farthest-point at p = 2 %, F-tor | -0.875, -0.575, -0.875 (Holm p about 0.001) | pilot does not support H1 to H3 |
| flow-guided vs random at p = 2 %, F-tor | -0.025 [-0.20, 0.15] | inconclusive at 20 pools |
| F-dist | recall lower for most selectors; flow overfits (train NLL about -4.5, held-out about 42, F-tor about 2.0 vs 2.2) | secondary representation, flow not retuned |
| paired SD of differences | 0.30 to 0.61 on non-degenerate contrasts | used for planning only |

Post-pilot protocol changes, all logged: fourth contrast (D9); pool counts and margin (D10); flow cache (D11, no numerical change).
**Nothing the pilot found changes a selector, the primary metric or the hypotheses.**

## 8. Reporting rules

- A not-positive result is reported as a negative result for this selector, in this design, on these trajectories. It is not "flows do not help", and it is not softened by the secondary k-center variant.
- Equivalent-to-random is reported as "no difference detectable at this precision and no larger than 0.10", not as "the flow is useless".
- The protocol SHA-256, git state, hardware, seeds, cell plan and `test_trajectory_read` go into the run manifest. Any change after the freeze is a new protocol version.
- Coverage numbers never reward alpha_L (held-out sets contain none); coverage is reported with recall as a trade-off.

## 9. Pre-freeze checks (all done before the freeze)

| check | result |
|---|---|
| margin justification refined (section 5), margin-free quantities added to the analysis | done |
| inference conditional on the reference trajectories: text audit, `SCOPE` in every analysis, alpha_L visits in the manifest | done (section 6) |
| exact decision rules (section 3), `bootstrap_seed` in the protocol, rules tested on synthetic truths | done |
| hashes: protocol, this document, deviations, reference config, 5 source globs, seeds, 12 training + 1 dev trajectory files (not the test file), package versions, git state | `freeze_record.json`, written by `cli freeze`; the runner re-checks it before and after the run |
| commit plan for all uncommitted changes | `.private/COMMIT_PLAN.md` (git-ignored, nothing staged) |
| validation | full test suites in both environments, run before the freeze |
| `final` (test trajectory, coverage only) | **not implemented and not run**; the test trajectory stays unread |

## 10. Execution

Sandbox, Linux, 2 workers, one thread per job (`OMP_NUM_THREADS=1`), spawn start method. The primary cell is computed first, then the grid; a
finished cell is never recomputed. Results are deterministic in (pool seed, flow seed, flow config), so worker count and order do not matter.
Commands: `python -m protein_md.selection.cli freeze | verify | confirmatory --plan | confirmatory --workers 2 | analyze`.
The sandbox is not the Mac: a native rerun would reproduce selections only if the numerical stack matches; the manifest records the hardware and packages.
