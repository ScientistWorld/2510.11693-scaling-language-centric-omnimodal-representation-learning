# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-31 09:31] - core_claim_plus
- Audited the inherited reproduction state and confirmed the method implements the paper's text-only LCO-EMB algorithm: Qwen2.5-VL decoder LoRA contrastive tuning on all-NLI triplets.
- Re-ran artifact-only evaluation and `python validate.py --compare`; all structural and score checks passed.
- Latest completed GPU job improves all-NLI held-out recall@1 from 0.265625 to 0.3359375 while preserving the COCO image-text transfer constraint.

## Stop Justification
- Completed at milestone `core_claim_plus`.
