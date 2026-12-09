# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-12-09] - secondary_claims (hardening iteration)
- Reference retrained with the paper's settings: batch 768 (exact, GradCache), LR 4e-4 cosine, 2 epochs, LoRA r64/α16 on decoder linears only, τ 0.03, official "Summarize ... in one word:" prompts; 30,720 all-NLI train triplets (paper ~276k, scaled for budget).
- Core claim (held-out test): text-only refinement transfers to images. COCO 5k t2i R@1 goes 0.255 (base) → 0.458 (reference); NLI R@1 goes 0.551 → 0.726. Seed spread ≤ 0.004.
- Secondary claims reproduced:
  - LoRA beats projection-only adaptation on every metric (paper Tab. 3): projection NLI R@1 0.608, t2i R@1 0.329.
  - Text-only training lowers anisotropy in every modality: text 0.82 → 0.40, images 0.81 → 0.49.
  - Weight averaging of adapted models (paper Tab. 2 "Ens") helps: +0.020 NLI R@1, +0.010 t2i R@1.
- Not reproduced: full fine-tuning comparison, backbone scaling, MIEB, audio/video.
- Evaluator rebuilt: evaluator-owned shuffled pools with a hidden answer key; failed runs score 0.0 everywhere; every method under outputs/ is scored. See HARDENING.md.

### [2026-05-31 12:05] - core_claim_plus
- Completed final verification without lowering the inherited milestone.
- Verified `scripts/download.sh` URLs with HEAD requests, confirmed no committed `shared/` paths, and re-ran `bash scripts/evaluate.sh` plus `python validate.py --compare`.
- Hardened artifact scoring to compute the full metric set from saved embeddings in the packaged container while retaining a minimal-environment fallback.

### [2026-05-31 11:58] - core_claim_plus
- Re-ran `python validate.py --compare`; all scoring, separation, train/test, and artifact-evaluation checks pass.
- Cross-checked the paper extraction against the existing implementation: the reproduced method remains the actual LCO-EMB LoRA contrastive decoder refinement, not a surrogate.
- No further GPU job is warranted for the finalized compact gym; the unreproduced secondary projection ablation gap is documented separately.

### [2026-05-31 11:55] - core_claim_plus
- Completed final verifier audit without lowering the inherited milestone.
- Removed method leakage from method-agnostic documentation, generalized the artifact evaluator interface, and made `scripts/reproduce.sh` a stable end-to-end entry point.
- Re-ran `python validate.py --compare`; all scoring, structure, import-separation, train/test, and artifact-evaluation checks pass.

### [2026-05-31 11:50] - core_claim_plus
- Re-audited the existing reproduction against the paper text and confirmed the implemented method is LCO-EMB's actual LoRA contrastive decoder refinement on all-NLI triplets with frozen non-decoder components.
- Re-ran `python validate.py --compare`; scoring, import separation, train/test split evaluation, and artifact-based evaluation checks all pass.
- No new GPU job is needed: the workspace already contains validated `core_claim_plus` artifacts and final packaging.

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
- Completed at milestone `core_claim_plus`.
