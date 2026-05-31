# Evaluation Targets

## Primary: all_nli_text_retrieval

Tests whether adapted language-centric embeddings retrieve the matching
entailed sentence for held-out NLI anchors better than the unadapted backbone.
The optional `linear_projection_text` baseline tests the paper's ablation claim
that LoRA adaptation is stronger than adding only a shallow projection head.

- **Metric**: `recall_at_1` (higher is better)
- **Supporting metric**: `mrr` (higher is better)
- **Constraint metric**: `anisotropy` (lower is better; embeddings should not collapse into a narrow cone)
- **How to run**: run `scripts/method.sh`, then `scripts/evaluate.sh`

## Constraint: coco_image_text_transfer

Tests whether text-side adaptation preserves usable image-text alignment when
the adapted decoder is re-used with the frozen vision pathway.

- **Metric**: `recall_at_1` (higher is better)
- **Supporting metric**: `ndcg_at_10` (higher is better)
- **Constraint metric**: `image_anisotropy` (lower is better; image embeddings should not collapse)
- **How to run**: run `scripts/method.sh`, then `scripts/evaluate.sh`
