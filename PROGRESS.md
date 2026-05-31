# Progress

## What Works

- Implemented the paper's core LCO-EMB computation: LoRA adaptation of the generative decoder with contrastive anchor/positive/hard-negative training on all-NLI triplets.
- Implemented artifact-based scoring in `eval/` that reads saved embedding metrics from `outputs/`.
- Downloaded Qwen2.5-VL-3B-Instruct weights and all-NLI triplet parquet files into `data/downloads/`.
- Linked COCO 2017 validation data from the local shared cache for this run; `scripts/download.sh` contains portable COCO fetches for fresh clones.
- Audited the implementation on continuation and fixed fragile PEFT device handling plus the accumulated-gradient tail step in the training loop.
- Achieved `method_runs`: the actual LoRA contrastive LCO-EMB training path now runs end to end on a GPU node and writes finite artifact-based scores.
- Achieved `core_claim`: the adapted decoder improves held-out all-NLI retrieval over the base while preserving the measured COCO image-text transfer constraint.

## Results

- Job `51dc5bcf-986` validated that the container, model loading, LoRA attachment, all-NLI triplet loop, artifact writing, and evaluator invocation execute on a GPU node.
- The same job did not produce a usable reproduction: with the paper learning rate on the much smaller effective batch, the adapted run produced NaN loss/embedding metrics and collapsed below the unadapted baseline. Those scores are invalid and are not claimed as a milestone.
- Job `d8815e35-ece` failed usefully: finite guards caught non-finite accumulated gradients before an optimizer step, so no corrupted adapted scores were written.
- Job `97e50f9f-4ca` completed with finite outputs. On 512 train triplets and 128 held-out eval triplets, the base reached recall@1 0.3359 / MRR 0.4018, while the adapted model reached recall@1 0.3281 / MRR 0.3950. This is a valid method run but not a core-claim reproduction because the adapted model is slightly worse than the base.
- The next job increases the reduced training/evaluation size, uses a larger contrastive microbatch, and fixes Qwen-VL image prompt formatting so the COCO image-text constraint can be measured.
- Job `55990e91-8ae` supports the core claim. On 2048 train triplets and 256 held-out eval triplets, base recall@1/MRR were 0.2930/0.3686 and LCO-EMB recall@1/MRR were 0.3125/0.3854. COCO image-text recall@1 was unchanged at 0.15625 and NDCG@10 increased from 0.4096 to 0.4182, indicating the text-side adaptation did not break the multimodal transfer check.
- The next job scales the same reproduced method to 4096 train triplets and 512 held-out eval triplets to test whether the improvement persists at a larger reduced setting.
- Paper reference context: Table 3 reports Qwen2.5-VL-3B base average 51.49 on MIEB-Sub18 and LCO-EMB text-only average 66.28.

## Remaining

- Confirm the core-claim improvement on a larger held-out evaluation.
- If the larger confirmation also succeeds, document it as `core_claim_plus` or expand to additional splits/settings.

## Issues

- The full MIEB benchmark is not packaged in this workspace; the first reproduction uses held-out all-NLI retrieval plus COCO image-text transfer as a scaled core-claim check.
- Prior `reference.json` entries used zero placeholders for scaled diagnostics. This was corrected to explicit reduced-run diagnostic targets, while the actual paper Table 3/Table 1 numbers are preserved separately in the same file for context.
- The first two GPU runs exposed numerical instability at the paper's reported LR and then at LR 2e-5 under reduced effective batch size. Evaluation now rejects non-finite metrics instead of serializing invalid JSON values.
- The first finite run did not include the COCO constraint score because Qwen-VL image prompts need an explicit image placeholder. The image path has been patched to use the processor chat template.

## Deviations from Paper

- Paper setting: LCO-EMB trains for 2 epochs with batch size 768 and reports MIEB benchmark results. Current run: scaled experiments with fewer all-NLI samples and smaller batches to fit the validation job; the next confirmation uses 4096 training triplets and 512 held-out evaluation triplets.
- Paper setting: LR 4e-4 with large-batch training. The next reduced-batch run uses LR 1e-5, fp32 adapter weights, gradient clipping, and skipped non-finite updates to preserve the contrastive LoRA procedure while avoiding the observed NaNs at small batch scale.
- Paper details not specified in the converted text: exact pooling and temperature. Current implementation uses last-token pooling and a fixed InfoNCE temperature, documented in `method/train_lco.py`.
