# Evaluation Targets

## Primary: all_nli_text_retrieval

Tests whether adapted language-centric embeddings retrieve the matching
entailed sentence for held-out NLI anchors better than the unadapted backbone.

- **Metric**: `recall_at_1` (higher is better)
- **Supporting metric**: `mrr` (higher is better)
- **Constraint metric**: `anisotropy` (lower is better; embeddings should not collapse into a narrow cone)
- **Ablation target**: compare `lco_emb_text_lora` against `linear_projection_text` in the same `all_nli_text_retrieval` results. The paper's ablation expects LoRA adaptation to beat a shallow projection-only baseline, but the current reduced reproduction does not show that.
- **How to run**: run `scripts/method.sh`, then `scripts/evaluate.sh`

## Constraint: coco_image_text_transfer

Tests whether text-side adaptation preserves usable image-text alignment when
the adapted decoder is re-used with the frozen vision pathway.

- **Metric**: `recall_at_1` (higher is better)
- **Supporting metric**: `ndcg_at_10` (higher is better)
- **Constraint metric**: `image_anisotropy` (lower is better; image embeddings should not collapse)
- **Ablation target**: include `linear_projection_text` in this same experiment to check whether a shallow text-trained projection preserves or distorts cross-modal matching relative to `lco_emb_text_lora` and `qwen2_5_vl_base`.
- **How to run**: run `scripts/method.sh`, then `scripts/evaluate.sh`
