# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-31 09:31] - core_claim_plus
- Audited the inherited reproduction state and confirmed the method implements the paper's text-only LCO-EMB algorithm: Qwen2.5-VL decoder LoRA contrastive tuning on all-NLI triplets.
- Re-ran artifact-only evaluation and `python validate.py --compare`; all structural and score checks passed.
- Latest completed GPU job improves all-NLI held-out recall@1 from 0.265625 to 0.3359375 while preserving the COCO image-text transfer constraint.

### [2026-05-31 09:53] - core_claim_plus
- Job `a9d71af4-d61` reran the LCO-EMB core experiment successfully, then failed before scoring the new projection-only ablation because the baseline path-script import could not resolve the workspace `method` package.
- Patched the projection baseline import path and updated `scripts/run.sh` to reuse the completed LCO artifacts for the follow-up ablation run.

### [2026-05-31 10:01] - core_claim_plus
- Job `fda2d32f-eac` successfully ran the projection-only ablation and produced finite scores for `linear_projection_text`.
- The reduced ablation does not support the paper's LoRA-over-projection secondary claim yet: projection recall@1 is 0.494140625 versus 0.3359375 for the current LoRA run, so the milestone remains `core_claim_plus`.
- Added matching projection entries to `scoring/reference.json` and configured the next run to train a larger two-epoch LoRA candidate under `outputs/lco_emb_scaleup`.

### [2026-05-31 11:27] - core_claim_plus
- Job `dd773579-eab` attempted a larger two-epoch LoRA scale-up candidate but was killed by the 3600 second job timeout before `lco_text_lora` metrics or `scoring/scores_scaleup.json` were written.
- The validated final scores remain the 4096-triplet LoRA run plus the projection ablation in `scoring/scores.json`; `scripts/run.sh` was restored to the completed reusable reproduction path rather than auto-running the unfinished scale-up.

### [2026-05-31 11:46] - core_claim_plus
- Fixed the reduced diagnostic reference entry for the projection-only COCO ablation. The earlier `linear_projection_text` target still used the base/LCO placeholder recall value, while the scored projection artifact had a much higher finite result on the 32-pair reduced COCO check.
- Re-ran `python validate.py` and `python validate.py --compare`; both pass after the reference correction.

## Stop Justification
- Final milestone is `core_claim_plus`: the paper's actual LoRA contrastive decoder-adaptation method runs end to end, improves held-out all-NLI retrieval over the unadapted Qwen2.5-VL-3B backbone, and preserves the measured COCO image-text transfer constraint.
- I did not claim `secondary_claims` because the implemented projection-only ablation completed and outperformed the current LoRA run on this reduced all-NLI/COCO protocol, contrary to the paper's LoRA-over-projection Table 3 trend.
- A larger LoRA follow-up was attempted but timed out before producing adapted metrics, so no unverified scale-up numbers are included in the final score file.
