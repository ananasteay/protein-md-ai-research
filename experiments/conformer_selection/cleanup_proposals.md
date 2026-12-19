# Proposed cleanups of hashed files (for a future protocol version; none applied)

Status: **proposal only.** Every file below is covered by `freeze_record.json` and was used by the confirmatory Stage A run. Editing any of them changes its SHA-256, so `selection cli verify` would report a mismatch and the provenance of `experiments/conformer_selection/confirmatory/` would no longer be checkable. The v1 files are committed byte-identical; the items below are candidates for a v2 commit made after the v1 freeze record is archived.

## Rules for applying them later

1. Commit the v1 files and `freeze_record.json` unchanged first (commit plan S1 to S5).
2. Apply the changes below in a separate commit titled `refactor(selection): ...`, never mixed with a protocol change.
3. Prove behaviour is unchanged before re-freezing: the full test suite, plus a short deterministic run (for example 4 pools, one cell) whose `rows.json` must be byte-identical before and after the refactor.
4. Write a new freeze record (`freeze_record_v2.json`) and keep the v1 record. The Stage A result stays attributed to v1.

## Findings

| # | File | Finding | Proposed change | Risk |
|---|---|---|---|---|
| 1 | `selection/confirmatory.py` | `import numpy as np` is unused | remove the import | none |
| 2 | `selection/design.py` | `import numpy as np` is unused | remove the import | none |
| 3 | `selection/study.py` | `from . import config as sel_config` is unused | remove the import | none |
| 4 | `generative/seeds.py` | `from pathlib import Path` is unused | remove the import | none |
| 5 | `selection/summary.py` | `table()` has no caller in `src`, `tests` or notebooks | delete, or cover with a test if kept | none |
| 6 | `selection/design.py` | `smallest_detectable_difference()` has no caller | delete, or use it in the design check | none |
| 7 | `selection/pilot_report.py` | `precision_summary()` has no caller | delete | none |
| 8 | `selection/density.py` | `FeatureFlow.history` is stored but never read | drop the field, or log it in the run manifest | changes the dataclass signature; check pickles and tests |
| 9 | `summary.py`, `pilot_report.py`, `confirmatory.py` | the "attach Holm-adjusted p to each row" loop is written three times | one helper in `inference.py`, for example `inference.with_holm(rows)` | touches the code path that produced the verdicts; needs the byte-identical rerun above |
| 10 | `inference.py`, `design.py` | `pools_for_half_width` (inference) and `half_width` / `pools_for_equivalence` (design) express the same normal approximation in two modules | keep one module for planning arithmetic | low; both have tests |
| 11 | `pilot_report.py` | `random_recall()` (hypergeometric chance level) lives in a report module, while `confirmatory.py` and notebooks 08 and 09 recompute it | move to `metrics.py` or `design.py` and import it | low |

Items 1 to 4 are lint-level and could be applied in a v1.1 without any behavioural risk, but they still change hashes, so they are batched with the rest.

## Not proposed

- No comment removal: the hashed modules carry almost no comments (0 or 1 per file); the docstrings state equations, units and assumptions and stay.
- No change to selectors, flow architecture, seeds, metric or statistics. Any such change is a new protocol, not a cleanup.
