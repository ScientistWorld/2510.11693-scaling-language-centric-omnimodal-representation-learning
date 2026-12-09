# Evaluation

## What is scored

The evaluator only reads embedding arrays. It never runs a model. A method
writes, for each split `train` (visible) and `test` (held out):

```
outputs/<method>/<split>/nli_queries.npy      one row per line of data/eval_pools/<split>/nli_queries.jsonl
outputs/<method>/<split>/nli_candidates.npy   one row per line of data/eval_pools/<split>/nli_candidates.jsonl
outputs/<method>/<split>/coco_captions.npy    one row per line of data/eval_pools/<split>/coco_captions.jsonl
outputs/<method>/<split>/coco_images.npy      one row per line of data/eval_pools/<split>/coco_images.jsonl
```

Requirements for each file:
- a 2-D floating-point array with exactly one row per manifest line, in
  manifest order;
- width between 1 and 4096, and the same width within each experiment
  (queries and candidates; captions and images);
- every value finite, and no all-zero row.

The evaluator L2-normalises the rows and ranks by cosine similarity. Which
query goes with which candidate, and which caption with which image, is stored
only in the evaluator's answer key. The manifests are shuffled independently.

**Failed runs.** If any pool of a split is missing or violates a rule above,
that split's run is marked failed and gets **0.0 on every metric of every
experiment**. This is the worst possible value.

**Ties** count against the method. A wrong item with exactly the same
similarity as the best correct item is ranked above it.

## Experiments and metrics

| experiment (weight) | metric | coefficient | definition |
|---|---|---|---|
| `all_nli_text_retrieval` (0.4) | `recall_at_1` | 1.0 | each premise ranks the full candidate pool (about 12k entailed and contradicting hypotheses from every premise, with its own text and conflicting labels masked); hit if an entailed hypothesis is first |
| | `mrr` | 0.5 | mean reciprocal rank of the first entailed hypothesis |
| | `hard_negative_accuracy` | 0.5 | share of (premise, entailed, contradicting) triplets where the entailed hypothesis is strictly closer |
| `coco_image_text_retrieval` (0.6) | `t2i_recall_at_1` | 1.0 | each of 25,000 captions ranks 5,000 images; hit if its own image is first |
| | `t2i_recall_at_5` | 0.5 | own image within the top 5 |
| | `i2t_recall_at_1` | 0.75 | each image ranks 25,000 captions; hit if one of its five captions is first |

All metrics are better when higher and lie in [0, 1]. The output files also
include anisotropy (mean pairwise cosine within each pool) under
`_diagnostics_unscored`. It is for information only and does not count toward
the score.

## Splits

| split | NLI source | COCO source | run with |
|---|---|---|---|
| `train` (visible) | all-NLI *dev* split: 5,882 premises, 12,315 candidates | 5,000 COCO train2017 images, 25,000 captions | `bash scripts/evaluate_train.sh` → `scoring/scores_train.json` |
| `test` (held out) | all-NLI *test* split: 5,923 premises, 12,378 candidates, 6,599 triplets | COCO val2017, 5,000 images, 25,000 captions | `bash scripts/evaluate_test.sh` → `scoring/scores_test.json` |

The two splits are built by the same procedure and give the same ranking of
methods. Every directory under `outputs/` that contains a split
sub-directory with pool files is scored. A method's name is its path under
`outputs/`, with `/` replaced by `__`.

## Baselines and reference (held-out test)

| method | NLI R@1 | NLI MRR | NLI HN acc | t2i R@1 | t2i R@5 | i2t R@1 |
|---|---|---|---|---|---|---|
| unadapted backbone (`qwen2_5_vl_base`) | 0.551 | 0.624 | 0.875 | 0.255 | 0.480 | 0.355 |
| projection-only baseline (`linear_projection_text`) | 0.608 | 0.690 | 0.923 | 0.329 | 0.581 | 0.410 |
| packaged reference (`lco_emb_text_lora`) | 0.726 | 0.793 | 0.958 | 0.458 | 0.713 | 0.577 |

The reference changes by at most 0.004 on any metric across training seeds.
