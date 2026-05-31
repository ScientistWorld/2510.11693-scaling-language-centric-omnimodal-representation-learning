# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-31 09:27] - core_claim_plus
- Implemented and ran the paper's LCO-EMB core algorithm: LoRA contrastive refinement of the Qwen2.5-VL generative decoder on all-NLI triplets.
- Verified artifact-based evaluation on held-out all-NLI text retrieval and COCO image-text transfer without `eval/` importing from `method/`.
- Reproduced the core claim at a reduced scale: the adapted decoder improves held-out text retrieval over the unadapted backbone while preserving the measured image-text transfer constraint.

## Stop Justification
- Completed at milestone `core_claim_plus`.
