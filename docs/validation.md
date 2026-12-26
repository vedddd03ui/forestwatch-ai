# Validation report (v0.2)
## What has and has not been done
| Item | Status |
|---|---|
| Software correctness tests (synthetic fixtures) | **99 passed, 0 failed, 0 skipped, 2 network tests deselected** (Affine 3.0.1); identical 99 passed with Affine 2.4.0 |
| Network tests (`pytest -m network`) | run explicitly in the sandbox: 2 failed (no DNS) - live access **unverified** |
| Tier A: weak-label agreement on real data | **NOT RUN** |
| Tier B: spatially held-out / separate-region weak-label agreement | **NOT RUN** |
| Tier C: change agreement with eligible Hansen years | **NOT RUN** (tooling + temporal logic implemented and unit-tested) |
| Independent validation (field/photo-interpreted, temporally matched) | **NOT DONE; no reference data in hand** |

Software tests prove code behaviour on synthetic inputs (for example: a 30x30-pixel cleared block gives one 9 ha polygon; cloud pixels never become loss; a 2023 scene is excluded from a 2021-label dataset; annual Hansen loss in the years containing an acquisition is excluded). They are **not** evidence of model accuracy and no model metric exists.

## Evaluation tiers
| Tier | Question answered | Reference | Independent? |
|---|---|---|---|
| A | How well does the model reproduce the weak labels? | WorldCover tree cover (same source as training) | no |
| B | Does that agreement hold on unseen tiles/regions? | WorldCover tree cover | no (same labelling source, even if geographically separate) |
| C | Do candidate losses agree with an independent loss product over a temporally defensible interval? | Hansen annual loss, eligible years only | partially (different sensor/method, but annual, 30 m, different definition) |
Report segmentation (A/B) and candidate-loss (C) results separately; do not describe A or B as validation.

## Protocol for a real run
1. Train on dataset blocks (`prepare_dataset.py`, 2021 imagery with 2021 labels). 2. `evaluate_model.py --split test` (tier B), and prepare a second region with `--role test-only`. 3. Run inference on 2021 and 2023 scenes; `evaluate_model.py --candidate-tif ... --hansen-tif ...` (tier C; reports `unavailable` if no eligible year). 4. For independent validation collect photo-interpreted samples (e.g. from very-high-resolution imagery) with known dates and compare per size class. Record every number only from the saved JSON files.
