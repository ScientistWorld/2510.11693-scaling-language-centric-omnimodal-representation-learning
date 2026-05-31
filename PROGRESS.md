# Progress

## What Works

- Implemented the paper's core LCO-EMB computation: LoRA adaptation of the generative decoder with contrastive anchor/positive/hard-negative training on all-NLI triplets.
- Implemented artifact-based scoring in `eval/` that reads saved embedding metrics from `outputs/`.
- Downloaded Qwen2.5-VL-3B-Instruct weights and all-NLI triplet parquet files into `data/downloads/`.
- Linked COCO 2017 validation data from the local shared cache for this run; `scripts/download.sh` contains portable COCO fetches for fresh clones.
- Audited the implementation on continuation and fixed fragile PEFT device handling plus the accumulated-gradient tail step in the training loop.

## Results

- Job `51dc5bcf-986` validated that the container, model loading, LoRA attachment, all-NLI triplet loop, artifact writing, and evaluator invocation execute on a GPU node.
- The same job did not produce a usable reproduction: with the paper learning rate on the much smaller effective batch, the adapted run produced NaN loss/embedding metrics and collapsed below the unadapted baseline. Those scores are invalid and are not claimed as a milestone.
- The next job adds finite-value guards, gradient clipping, and a scaled-run learning rate to test whether the actual LCO-EMB computation can train stably under the reduced budget.
- Paper reference context: Table 3 reports Qwen2.5-VL-3B base average 51.49 on MIEB-Sub18 and LCO-EMB text-only average 66.28.

## Remaining

- Re-run the scaled method end to end with stable numerics and write finite `scoring/scores.json`.
- Inspect whether text retrieval improves over the base backbone and whether image-text transfer remains measurable.
- If the smoke run succeeds, expand sample counts or add more evaluation settings toward `core_claim_plus`.

## Issues

- The full MIEB benchmark is not packaged in this workspace; the first reproduction uses held-out all-NLI retrieval plus COCO image-text transfer as a scaled core-claim check.
- Prior `reference.json` entries used zero placeholders for scaled diagnostics. This was corrected to explicit reduced-run diagnostic targets, while the actual paper Table 3/Table 1 numbers are preserved separately in the same file for context.
- The first GPU run exposed numerical instability at the paper's reported LR when the batch is reduced from 768 to an effective batch of 16. Evaluation now rejects non-finite metrics instead of serializing invalid JSON values.

## Deviations from Paper

- Paper setting: LCO-EMB trains for 2 epochs with batch size 768 and reports MIEB benchmark results. Current run: scaled smoke test with fewer all-NLI samples and smaller effective batch to fit the first validation job.
- Paper setting: LR 4e-4 with large-batch training. The next reduced-batch smoke test uses LR 2e-5 plus gradient clipping to preserve the contrastive LoRA procedure while avoiding the observed NaNs at tiny batch scale.
- Paper details not specified in the converted text: exact pooling and temperature. Current implementation uses last-token pooling and a fixed InfoNCE temperature, documented in `method/train_lco.py`.
