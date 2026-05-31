# Evaluation Targets

## Primary: all_nli_text_retrieval

Tests whether candidate embeddings retrieve the matching entailed sentence for
held-out NLI anchors better than the unmodified reference system.

- **Metric**: `recall_at_1` (higher is better)
- **Supporting metric**: `mrr` (higher is better)
- **Constraint metric**: `anisotropy` (lower is better; embeddings should not collapse into a narrow cone)
- **Ablation target**: compare the proposed system against the included
  lightweight projection baseline in the same `all_nli_text_retrieval`
  results. The current reduced reproduction does not show the expected
  advantage on this ablation.
- **How to run**: run `scripts/method.sh`, then `scripts/evaluate.sh`

## Constraint: coco_image_text_transfer

Tests whether a candidate system preserves usable image-text alignment rather
than improving text retrieval at the expense of cross-modal matching.

- **Metric**: `recall_at_1` (higher is better)
- **Supporting metric**: `ndcg_at_10` (higher is better)
- **Constraint metric**: `image_anisotropy` (lower is better; image embeddings should not collapse)
- **Ablation target**: include the lightweight projection baseline in this same
  experiment to check whether it preserves or distorts cross-modal matching
  relative to the proposed and unmodified systems.
- **How to run**: run `scripts/method.sh`, then `scripts/evaluate.sh`
