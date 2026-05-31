# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-31 09:28] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's actual LCO-EMB procedure rather than a surrogate: LoRA contrastive decoder adaptation on all-NLI triplets with the multimodal backbone reused for image-text transfer.
- Verified `scripts/evaluate.sh` standalone regenerates `scoring/scores.json` from saved artifacts and `python validate.py --compare` passes.
- Restored the inherited `core_claim_plus` milestone after audit; no integrity issue was found that required downgrading the reproduction.

### [2026-05-31 09:27] - core_claim_plus
- Implemented and ran the paper's LCO-EMB core algorithm: LoRA contrastive refinement of the Qwen2.5-VL generative decoder on all-NLI triplets.
- Verified artifact-based evaluation on held-out all-NLI text retrieval and COCO image-text transfer without `eval/` importing from `method/`.
- Reproduced the core claim at a reduced scale: the adapted decoder improves held-out text retrieval over the unadapted backbone while preserving the measured image-text transfer constraint.

## Stop Justification
- Completed at milestone `core_claim_plus`.
