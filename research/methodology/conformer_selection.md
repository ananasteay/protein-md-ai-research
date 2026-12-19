# Flow-guided receptor-conformer selection: methodology

Status (2026-12-19): this file fixes the design. Stage A ran under the frozen protocol (`experiments/conformer_selection/confirmatory_protocol.md`) and did not meet its positive criterion. Stage B ran on three 10 ns replicas of the corrected Factor Xa system and did not meet its 10% gate. Stage C (docking) has not been started. Results: `research/report.md`; the text below is the original plan and is not rewritten.

## 1. Question and claim

> Under a matched receptor budget and a fixed docking protocol, does choosing MD receptor frames with a normalizing-flow density model change (a) coverage of held-out conformations and (b) retrospective enrichment, relative to random, PCA + K-means, farthest-point, GMM and KDE selection?

The contribution is a **controlled comparison** on one finite MD reference with controlled rare-state resampling (alanine dipeptide: 14 OpenMM trajectories with 4 ns of production each, autocorrelated, with the αL basin carried essentially by one trajectory; resampling changes the prevalence of real frames and is not exact ground truth) and one target (Factor Xa). It is not a new docking method, not a binding-affinity predictor and not a claim about drug discovery in general. Docking scores are not binding affinities. A null result is an admissible outcome (§8).

## 2. Three evaluations that must stay separate

| Layer | Object | Valid metrics | Not valid here |
|---|---|---|---|
| L1 Boltzmann reweighting (existing, Phase 3) | Cartesian flow with energy `u(x)` and exact Jacobian | `log w = -u - log q`, Kish ESS, JS vs reference | — |
| L2 Feature-space density model (new) | Flow / GMM / KDE on selection features | Held-out feature-space NLL (same features, same measure), density-quantile calibration, mass assigned to held-out states, seed spread | **ESS, importance weights, "Boltzmann generator"** (no target energy, no Jacobian to Cartesian) |
| L3 Selection outcome | k selected real frames | Rare-state recall, coverage RMSD, docking enrichment | — |

Rules: the feature flow is called a *density model*; no ESS is computed for it; L1 numbers (ESS 1327 at the pipeline evaluation seed 1; 1.8–1327 over six evaluation seeds of one trained model, which is sampling variance and not training-seed variance) are never reused as evidence about selection quality. L2 NLLs are comparable only between models fitted on the same features.

## 3. What the alanine-dipeptide reference can and cannot support

The αL basin is carried essentially by one reference trajectory (trajectory 2); JS differences below ~0.02–0.03 are inside the reference noise floor. Consequences:

- **Controlled rare-state resampling (CRR)** — real frames, αL subsampled to a set fraction `p` of the pool. It asks: *given that αL is present at prevalence p, does a selector pick it, and how well does the selection cover the rest?* The prevalence is set by the experimenter. It says nothing about natural αL population.
- **Independent αL generalization** — selecting on one set of αL observations and covering αL from an independent source. The existing data cannot test this: every αL frame comes from the same trajectory, and splitting that trajectory in time leaks through autocorrelation. Claims of this kind need new independent αL data (optional extension E1) and are not made from CRR.
- Before any run, tabulate αL frame counts per trajectory. If the held-out trajectory contains no αL, coverage metrics on it exclude αL and say so.
- Reports use "CRR recall" for the former and never "αL generalization" unless E1 exists.

## 4. Stage A — alanine-dipeptide testbed (essential)

**Data.** 14 reference trajectories (12 train / 1 dev / 1 test). Candidate pools are drawn from train trajectories only; coverage is measured on dev (development) and, once, on test (final). The split is by trajectory, never by frame.

**Features** (fixed before analysis; both reported): F-tor — backbone φ, ψ through the existing cut-and-logit map; F-dist — heavy-atom pairwise distances, standardized on the pool. Sin/cos pairs are excluded (density on a circle is degenerate). The testbed is low-dimensional: a null result here does not transfer to ~20-dimensional pocket features.

**Selectors** (k frames, always real frames, nearest to the chosen point in feature space): random; PCA + K-means; farthest-point; GMM (components by BIC); KDE inverse-density; flow-guided (k-means++ in the flow latent space, snapped to the nearest pool frame). The flow-guided variant, architecture and training budget are frozen in the protocol; flow-latent k-center is a secondary variant.

**Pools.** Real frames, thinned to approximately independent samples (stride from the per-trajectory autocorrelation time), αL fraction `p ∈ {0.5, 1, 2, 5}%`, `k ∈ {3, 5, 8}`.

**Metrics.**
- **Primary:** CRR recall — fraction of selections containing ≥1 αL frame, at `k = 5`, `p = 2%`.
- Secondary: coverage RMSD (mean and 95th percentile, heavy atoms, to the nearest selected frame) over held-out frames; recall of the other basins; across-seed variance; L2 NLL.
- External to the flow: no primary or coverage metric uses the flow's own likelihood.

**Unit of analysis.** The resampled pool. Flow seeds are averaged within a pool before comparison.

## 5. Pilot before scaling

The pilot fixes feasibility and variance; it is not evidence.

| | Pilot | Confirmatory |
|---|---|---|
| Pools | 20 | up to 200, set from the pilot variance (target CI half-width), capped |
| Flow seeds / pool | 2 | 5 |
| Grid | `k=5`, `p ∈ {1, 5}%`, F-tor | full grid, both feature sets |
| Test trajectory | untouched | read once, after freezing |
| Seeds | pilot-only seed set | disjoint seed set |

Allowed after the pilot, once, each logged in `experiments/conformer_selection/deviations.md`: bug fixes; moving the primary `p` if all selectors sit at floor or ceiling; choosing the pool count. Not allowed: changing selectors, hypotheses or the primary metric after seeing selector rankings. The protocol file is frozen by recording its SHA-256 in the run manifest (there is no commit history to anchor it).

## 6. Stage B — Factor Xa (essential)

Started only after the protocol decisions on histidine protonation, structural ions and HETATM records were approved (2026-12-17).

- **MD:** ≥3 independent replicas with different velocity seeds. With fewer, Stage B is exploratory and uses block splits (a weaker design, stated as such). Reference system: 1FJS (X-ray, 1.92 Å, inhibitor ZK-807834 / Z34, CA and CL ions) — an inhibitor-bound crystal, so a crystal-only baseline favours ligands resembling Z34.
- **Features:** a pocket feature set chosen from structure before looking at any trajectory (S1 around Asp189, S4 aromatic box Tyr99/Phe174/Trp215, 99-loop, catalytic triad), with a sensitivity run dropping each group. Gate: if pocket features vary little beyond thermal noise, Stage B reports that and stops at coverage.
- **Coverage:** held-out replicas (all-atom pocket RMSD) and, as an external check, experimental FXa complexes chosen by a rule applied to a live RCSB query (UniProt P00742, X-ray, resolution cut-off, one non-covalent ligand) and frozen with its date in the manifest. Verified examples of what such a query returns: 1FJS (Z34, 1.92 Å), 2P16 (apixaban, 2.30 Å), 2W26 (rivaroxaban, 2.08 Å), 1EZQ (RPR128515, 2.20 Å), 3KL6 (TAK-442, 1.45 Å).

## 7. Stage C — retrospective docking (essential after B)

- **Benchmark:** DUD-E FA10 as the primary set, plus a property-only baseline and, if its Factor X set is confirmed to be FXa, a DEKOIS 2.0 subset (see §10). DUD-E carries analogue and decoy bias; a scaffold-cluster bootstrap and the property-only baseline are mandatory.
- **Docking:** AutoDock Vina with fixed exhaustiveness, a box defined from pocket residues (not the ligand), fixed ligand preparation and several seeds per receptor. Redock the crystal ligand first; gate: pose RMSD under ~2 Å.
- **Docking matrix.** Dock once: candidate receptors (random pool, each selector's frames, crystal) × ligands. Build every ensemble offline as a column subset, so budgets are equal by construction. Overlapping random subsets are reported as a distribution.
- **Arms at equal receptor count `k`:** crystal; crystal × k Vina seeds (isolates extra-sampling gains); random k; PCA + K-means; flow-guided; best of GMM / farthest-point.
- **Fusion rule (fixed in advance):** rank-based reciprocal-rank fusion primary; minimum score secondary. This is a design choice, not a literature result.
- **Primary metric:** EF1%. ROC-AUC and PR-AUC secondary. Report effect sizes with scaffold-cluster bootstrap CIs.

## 8. Statistics, success criteria and null results

- Paired design on identical pools; bootstrap 95 % CIs on paired differences; three pre-specified contrasts (flow vs PCA + K-means, vs GMM, vs farthest-point) with Holm correction. All other comparisons are descriptive.
- Equivalence margin δ for the primary metric is set from the pilot variance before the confirmatory run.
- **Positive (Stage A):** flow-guided beats GMM and farthest-point on the primary metric, CIs excluding zero, in ≥2 of 3 `k` values, and is not worse than PCA + K-means on basin recall.
- **Null:** a CI inside ±δ is reported as "no difference detectable at this precision, in this design". It is not reported as "flows do not help".
- **Stage B:** no superiority claim without a CI excluding zero against the crystal × k and random controls.
- Every conclusion is scoped to: one system per stage, one force field, the replicas run, the `k` grid, Vina, the fusion rule, one target. No claim of binding affinity, drug discovery, equilibrium sampling or acceleration.

## 9. Essential vs optional

| Essential | Optional extensions |
|---|---|
| Stage A with six selectors, CRR, pilot then confirmatory | E1 new independent αL data (metadynamics / αL-seeded runs) for true αL generalization |
| ≥3 FXa replicas, pre-set pocket features | RegFlow-style training of the feature flow |
| Coverage vs held-out replicas and PDB complexes | Mode-coverage diagnostics (arXiv 2609.09473) |
| Docking matrix with crystal × k and random controls | BioEmu-generated ensemble as an extra arm |
| Report including null results | Second engine, second benchmark, second target |

## 10. Verification log (2026-12-17)

Checked on 2026-12-17. "Read" means the source's own page or abstract was retrieved; no paper was read in full.

| Item | Result |
|---|---|
| DOIs (Noé 2019; Chen 2019 DUD-E bias; Mysinger 2012; Bauer 2013 DEKOIS 2.0; Bajusz 2019 fusion rules; Adler 2000; Pinto 2007; Roehrig 2005; Maignan 2000; Fujimoto 2010) | Resolve in Crossref; title, first author, year match; no retractions |
| PDB 1FJS, 2P16, 2W26, 1EZQ, 3KL6 | Confirmed on RCSB pages (titles, ligands, resolution above); all FXa (UniProt P00742 confirmed for 3KL6) |
| arXiv 2506.01158 (RegFlow) | Exists; the arXiv page names **no venue**. An earlier claim of "ICLR 2026" is **not confirmed** — cite as arXiv preprint |
| arXiv 2609.09473 (mode coverage, KLXX) | Exists, 2026-09-08; abstract names no molecular system |
| arXiv 2611.14287 (ANTIOCH-VS) | Exists, Nov 2026. Abstract: AF2-RAVE/SPIB metastable states, DOCK6 or Vina, JAK2 and ADRB2 on DUD-E, top-20 hit rate ~20 % and ~60 % vs ~1–2 % random. Its appendix warns that absolute DUD-E enrichment reflects the scoring-function/decoy pairing. **Earlier statements about a 5-component GMM, LogAUC values and reciprocal-rank fusion were not reproduced in this check and are withdrawn** |
| arXiv 2406.14426, 1812.01729 | Exist (Transferable BG; Boltzmann Generators preprint) |
| arXiv 2406.01524 | Exists but its title is "Coarse Grained Molecular Dynamics with Normalizing Flows"; the earlier "flow in CV space" description is dropped |
| LIT-PCBA | 15 targets; no Factor Xa among the 13 rows retrieved (the remaining two are PKM2 and VDR from memory). Not usable for FXa. Audit: arXiv 2507.21404 |
| DEKOIS 2.0 | Site lists "Factor X (prothrombinase)" among ~77 entries (hand count, approximate; the paper reports 81 sets). **Assumed FXa, unconfirmed** |
| DUD-E FA10 | Target page unreachable (robots). Actives/decoy counts and the reference PDB (3KL6, from memory) are **unverified**. DUD-E overall: 102 targets, 50 decoys per ligand |
| BioEmu docking study (IJMS 27(6):2896), NeuralPLexer individual-docking, GaMD GPCR docking, LaTF, classic ensemble-docking papers | Not re-checked in this session. Do not cite or quote figures until verified |

Gate G0 closes these open rows before Stage C.

## References (verified to resolve)

- Noé et al. 2019, Science — https://doi.org/10.1126/science.aaw1147
- Chen et al. 2019, PLOS ONE — https://doi.org/10.1371/journal.pone.0220113
- Mysinger et al. 2012, J Med Chem — https://doi.org/10.1021/jm300687e
- Bauer et al. 2013, J Chem Inf Model — https://doi.org/10.1021/ci400115b
- Bajusz et al. 2019, Molecules — https://doi.org/10.3390/molecules24152690
- Adler et al. 2000 (1FJS) — https://doi.org/10.1021/bi001477q
- Rehman et al., arXiv:2506.01158; Feng et al., arXiv:2609.09473; Hasdemir et al., arXiv:2611.14287; Klein & Noé, arXiv:2406.14426 — abstract-level reading only
