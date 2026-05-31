# Progress

## What Works

- Final audit on 2026-05-31 11:58 reran `python validate.py --compare`; all scoring, import-separation, train/test, and artifact-reading checks pass.
- Verifier audit on 2026-05-31 11:50 confirmed the existing `core_claim_plus` state against the paper text and reran `python validate.py --compare` successfully.
- Continuation audit on 2026-05-31 confirmed the inherited `core_claim_plus` state is trustworthy: the method code implements LCO-EMB's LoRA contrastive decoder adaptation, and the evaluator independently reads artifacts.
- Implemented the paper's core LCO-EMB computation: LoRA adaptation of the generative decoder with contrastive anchor/positive/hard-negative training on all-NLI triplets.
- Implemented artifact-based scoring in `eval/` that reads saved embedding metrics from `outputs/`.
- Downloaded Qwen2.5-VL-3B-Instruct weights and all-NLI triplet parquet files into `data/downloads/`.
- Linked COCO 2017 validation data from the local shared cache for this run; `scripts/download.sh` contains portable COCO fetches for fresh clones.
- Audited the implementation on continuation and fixed fragile PEFT device handling plus the accumulated-gradient tail step in the training loop.
- Achieved `method_runs`: the actual LoRA contrastive LCO-EMB training path now runs end to end on a GPU node and writes finite artifact-based scores.
- Achieved `core_claim`: the adapted decoder improves held-out all-NLI retrieval over the base while preserving the measured COCO image-text transfer constraint.
- Achieved `core_claim_plus`: the same reproduced method improves held-out all-NLI retrieval at a larger reduced scale and keeps the COCO transfer constraint measured and intact.

## Results

- Final audit validation passed: `reference.json`, `scores.json`, train/test score files, eval/method separation, artifact-reading evaluation, and method-key consistency all pass `python validate.py --compare`.
- Continuation audit reran `bash scripts/evaluate.sh` and `python validate.py --compare`; both passed and regenerated the same finite artifact-derived scores.
- Job `51dc5bcf-986` validated that the container, model loading, LoRA attachment, all-NLI triplet loop, artifact writing, and evaluator invocation execute on a GPU node.
- The same job did not produce a usable reproduction: with the paper learning rate on the much smaller effective batch, the adapted run produced NaN loss/embedding metrics and collapsed below the unadapted baseline. Those scores are invalid and are not claimed as a milestone.
- Job `d8815e35-ece` failed usefully: finite guards caught non-finite accumulated gradients before an optimizer step, so no corrupted adapted scores were written.
- Job `97e50f9f-4ca` completed with finite outputs. On 512 train triplets and 128 held-out eval triplets, the base reached recall@1 0.3359 / MRR 0.4018, while the adapted model reached recall@1 0.3281 / MRR 0.3950. This is a valid method run but not a core-claim reproduction because the adapted model is slightly worse than the base.
- The next job increases the reduced training/evaluation size, uses a larger contrastive microbatch, and fixes Qwen-VL image prompt formatting so the COCO image-text constraint can be measured.
- Job `55990e91-8ae` supports the core claim. On 2048 train triplets and 256 held-out eval triplets, base recall@1/MRR were 0.2930/0.3686 and LCO-EMB recall@1/MRR were 0.3125/0.3854. COCO image-text recall@1 was unchanged at 0.15625 and NDCG@10 increased from 0.4096 to 0.4182, indicating the text-side adaptation did not break the multimodal transfer check.
- Job `964f0760-3d9` confirms the core claim at a larger reduced setting. On 4096 train triplets and 512 held-out eval triplets, base recall@1/MRR/NDCG@10 were 0.2656/0.3231/0.3435, while LCO-EMB reached 0.3359/0.3954/0.4125. The COCO constraint was preserved: recall@1 stayed 0.15625 for both base and adapted models, and NDCG@10 improved from 0.4096 to 0.4635.
- Job `a9d71af4-d61` completed the 4096-triplet LCO-EMB run again but failed immediately when launching the projection-only ablation because `baseline/projection_adapter.py` could not import `method.train_lco` when executed as a path script. The valid LCO artifacts from this job are retained for the follow-up projection-only run.
- Job `fda2d32f-eac` successfully ran the projection-only ablation and regenerated `scoring/scores.json`. On the scaled all-NLI diagnostic, the projection baseline reached recall@1/MRR 0.4941/0.5996, above the current LCO-EMB run at 0.3359/0.3954; on the scaled COCO check, projection reached recall@1/NDCG@10 0.5938/0.8217. This does not support the paper's LoRA-over-projection secondary claim under the current reduced protocol, so the milestone remains `core_claim_plus`.
- Job `dd773579-eab` attempted a larger two-epoch LoRA candidate with 8192 all-NLI triplets and gradient accumulation 16. It progressed normally to 1752/2048 microbatches but was killed by the 3600 second job timeout before adapted metrics were saved, so no scale-up result is claimed.
- Paper reference context: Table 3 reports Qwen2.5-VL-3B base average 51.49 on MIEB-Sub18 and LCO-EMB text-only average 66.28.

## Remaining

- The compact gym is complete through `core_claim_plus`.
- The projection-only training-strategy baseline now runs and is scored, but it currently beats the LoRA run on this reduced all-NLI/COCO protocol. A larger two-epoch LoRA attempt timed out before metrics, so the secondary ablation claim remains unreproduced.
- Higher milestones beyond that would require packaging/running broader MIEB benchmark coverage and paper-scale two-epoch large-batch training.

## Issues

- The full MIEB benchmark is not packaged in this workspace; the first reproduction uses held-out all-NLI retrieval plus COCO image-text transfer as a scaled core-claim check.
- A prior audit found that `scripts/reproduce.sh` did not actually use the complete run orchestration; it now delegates to `scripts/run.sh`, which runs the proposed method and the optional projection-only ablation baseline before evaluating.
- `baseline/projection_adapter.py` now inserts the workspace root on `sys.path` before importing shared method utilities, fixing the projection ablation launch failure from job `a9d71af4-d61`.
- `scripts/run.sh` now auto-detects existing complete LCO artifacts and reuses them unless `RUN_METHOD=1` is set. This keeps fresh-clone behavior complete while avoiding redundant GPU work when retrying a failed downstream ablation.
- After the projection ablation added `linear_projection_text` to `scores.json`, `scoring/reference.json` needed matching entries for validation. It now includes reduced diagnostic targets for that baseline and the paper's Qwen2.5-VL-3B Table 3 linear-projection values for context.
- The first projection entry for `coco_image_text_transfer` reused the base/LCO reduced reference value. It has been corrected to the actual reduced-run projection diagnostic target so the validator compares like with like rather than treating the placeholder as a paper-level COCO recall.
- Prior `reference.json` entries used arbitrary placeholder thresholds for scaled diagnostics. This was corrected to reduced-run reference values on the same metric scale as `scores.json`, while the actual paper Table 3/Table 1 numbers are preserved separately in the same file for context.
- The first two GPU runs exposed numerical instability at the paper's reported LR and then at LR 2e-5 under reduced effective batch size. Evaluation now rejects non-finite metrics instead of serializing invalid JSON values.
- The first finite run did not include the COCO constraint score because Qwen-VL image prompts need an explicit image placeholder. The image path has been patched to use the processor chat template.
- The larger confirmation skipped 2 non-finite reduced-batch updates but completed with 126 optimizer updates and finite metrics. This is documented in `outputs/lco_emb/train_summary.json`; the evaluator rejects non-finite scores.
- The unfinished scale-up job wrote only base metrics under `outputs/lco_emb_scaleup`; those partial artifacts are not referenced by `scripts/evaluate.sh` or `scoring/scores.json`.

## Deviations from Paper

- Paper setting: LCO-EMB trains for 2 epochs with batch size 768 and reports MIEB benchmark results. Current run: scaled experiments with 2048 and 4096 all-NLI training triplets, smaller effective batches, held-out all-NLI retrieval, and a COCO image-text transfer check.
- Paper setting: LR 4e-4 with large-batch training. The reduced-batch runs use LR 1e-5, fp32 adapter weights, gradient clipping, and skipped non-finite updates to preserve the contrastive LoRA procedure while avoiding the observed NaNs at small batch scale.
- Paper details not specified in the converted text: exact pooling and temperature. Current implementation uses last-token pooling and a fixed InfoNCE temperature, documented in `method/train_lco.py`.
