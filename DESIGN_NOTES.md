# Design Notes

> **Superseded (2026-12-09):** describes the previous evaluator and reference (score_slice.py, 4,096-triplet reference). The current design is documented in HARDENING.md, briefing/evaluation.md and scoring/.

## Checks performed

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script calls `eval/train/score_slice.py` and writes `scoring/scores_train.json`; the test script calls `eval/test/score_slice.py` and writes `scoring/scores_test.json`.
- Checked that both slice evaluators discover saved method artifacts from output directories and do not import `method/`.
- Checked for train/test cross-import path references with grep. No cross-imports were found.
- Checked for forbidden paper-agreement metric names in the split evaluators and `scoring/reference.json`. No forbidden metric names were found.
- Checked that `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both split evaluation scripts.

## Changes made

- Added `recall_at_5` to both train and test slice scorers for text retrieval and image-text transfer. This makes the visible and held-out scores less dependent on a single exact top-1 metric.
- Added `positive_gt_negative_rate` to the all-NLI text retrieval scorers. This directly probes hard-negative separation, making it harder to game retrieval by broad similarity shifts alone.
- Added `median_rank` to the COCO image-text transfer scorers. This catches methods that occasionally hit top-1 while degrading typical cross-modal rank quality.
- Added required metric descriptions to every metric in `scoring/reference.json`.
- Added the new metric definitions to existing experiments only; no new experiments were created.

## Runtime concerns for the next iteration

- The new metrics are computed from saved `.npz` artifacts and should remain lightweight, but they have not been run in this file-only iteration.
- `recall_at_5` can saturate if a future run produces a very small slice. The existing split requires at least four artifacts, but larger artifact sets are preferable for this metric to remain informative.
- `scoring/reference.json` now defines metrics that older `scoring/scores.json` does not contain. This is expected for this design pass; the runner iteration should regenerate scores with the updated train/test evaluators.
- The paper markdown path supplied in the prompt was not present on disk during this pass, so metric choices were based on the existing workspace scoring targets and evaluator artifacts.
