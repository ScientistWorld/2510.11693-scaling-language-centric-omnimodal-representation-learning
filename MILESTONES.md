# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-31 08:20] - none
- Read the paper summary and extracted the core LCO-EMB reproduction target.
- Implemented the method, evaluation scaffolding, downloads, and container setup.
- Preparing the first compute-node smoke test; no milestone above `none` is claimed until the job runs successfully.

### [2026-05-31 08:40] - none
- Audited continuation state and found no completed job artifacts or scores.
- Fixed training-loop and scoring-reference issues before resubmitting a smaller smoke test.

### [2026-05-31 09:05] - none
- Reviewed job `51dc5bcf-986`: the method executed mechanically, but the adapted training produced NaN loss and non-finite metrics.
- Added finite-metric guards, gradient clipping, and a reduced scaled-run learning rate before resubmitting; no milestone above `none` is claimed until the reproduced scores are finite and meaningful.

### [2026-05-31 09:22] - none
- Reviewed job `d8815e35-ece`: finite guards stopped training on non-finite accumulated gradients before writing adapted results.
- Kept the milestone at `none` and prepared another retry with fp32 LoRA adapter weights, lower LR, skipped overflow updates, and stale-output cleanup.

### [2026-05-31 09:40] - method_runs
- Reviewed job `97e50f9f-4ca`: LCO-EMB LoRA contrastive training completed with finite loss, finite held-out all-NLI metrics, and `scoring/scores.json` written by the evaluator.
- The adapted model did not yet beat the unadapted base, so `core_claim` is not claimed; next run expands the reduced experiment and fixes image-prompt handling for the COCO constraint target.

## Stop Justification
