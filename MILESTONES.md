# Reproduction Milestones

**Current: core_claim_plus**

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

### [2026-05-31 10:05] - core_claim
- Reviewed job `55990e91-8ae`: with 2048 all-NLI train triplets and batch size 4, LCO-EMB improved held-out text retrieval over the frozen base (recall@1 0.3125 vs 0.2930, MRR 0.3854 vs 0.3686).
- The COCO image-text constraint is now scored and retained (recall@1 0.15625 for both base and adapted; NDCG@10 slightly higher after adaptation), so the minimum core claim is supported.
- Prepared a larger 4096-triplet / 512-eval confirmation run to push beyond the minimum.

### [2026-05-31 10:28] - core_claim_plus
- Reviewed job `964f0760-3d9`: the larger confirmation run strengthened the result on 512 held-out all-NLI triplets (base recall@1/MRR 0.2656/0.3231; LCO-EMB 0.3359/0.3954).
- The COCO constraint remained measured and preserved (recall@1 0.15625 for both; NDCG@10 improved from 0.4096 to 0.4635).
- Final `scoring/scores.json` contains both the benefit experiment and constraint experiment, so the environment is usable for future agents.

## Stop Justification
- Stopping at `core_claim_plus`: the paper's actual LCO-EMB computation is implemented, runs end to end, improves the primary held-out text retrieval metric at two reduced scales, and preserves the measured multimodal transfer constraint. Remaining gaps are full MIEB benchmark coverage and paper-scale 2-epoch large-batch training, which are beyond the current compact gym target.
