# Evaluation Targets

The paper's numbers (MIEB-Sub18 / MIEB-Lite) are not at this scale. They are
kept for context under `_paper_reported_numbers` in `scoring/reference.json`.
The targets below are what the gym measures on the held-out test pools
(`bash scripts/evaluate_test.sh`). The visible train split
(`bash scripts/evaluate_train.sh`) is measured the same way.

## Benefit: all_nli_text_retrieval (weight 0.4)

Held-out all-NLI test split: 5,923 premises retrieve among 12,378 hypotheses,
plus 6,599 hard-negative triplets.

| metric (coef) | base | projection | **reference** |
|---|---|---|---|
| `recall_at_1` (1.0, primary) | 0.551 | 0.608 | **0.726** |
| `mrr` (0.5) | 0.624 | 0.690 | **0.793** |
| `hard_negative_accuracy` (0.5) | 0.875 | 0.923 | **0.958** |

Paper claim reproduced: text-only contrastive refinement beats the unadapted
backbone, and LoRA adaptation beats projection-only adaptation (paper Table 3).

## Benefit and constraint: coco_image_text_retrieval (weight 0.6)

COCO val2017, 5,000 images and 25,000 captions. No image-text training is
allowed, so this measures transfer. It is also the constraint: improvements in
text retrieval must not come at the cost of cross-modal alignment.

| metric (coef) | base | projection | **reference** |
|---|---|---|---|
| `t2i_recall_at_1` (1.0, primary) | 0.255 | 0.329 | **0.458** |
| `t2i_recall_at_5` (0.5) | 0.480 | 0.581 | **0.713** |
| `i2t_recall_at_1` (0.75) | 0.355 | 0.410 | **0.577** |

Paper claim reproduced: the text-only refinement transfers to images (the
paper's central claim), and LoRA transfers better than projection-only tuning.

## Noise and headroom

- Seed noise: three training seeds of the reference differ by at most 0.004
  on any test metric.
- Headroom: no metric is near its bound. Variants the paper itself motivates
  score higher. For example, a weight average of two adapted models raises
  text R@1 by 0.020 and t2i R@1 by 0.010 over the reference.

## Diagnostics (unscored)

Mean pairwise cosine (anisotropy) for each pool is reported under
`_diagnostics_unscored`. The paper's secondary claim, that text-only training
reduces anisotropy in every modality, holds:
- base: about 0.81–0.83;
- reference: about 0.40–0.51, for both text and image pools.

It is not scored, because a uniform shift of all embeddings changes it without
changing any ranking.

## How to run

```
bash scripts/download.sh                      # weights, all-NLI, COCO images/captions
bash scripts/reproduce.sh                     # baselines + reference + both evaluations
bash scripts/evaluate_test.sh                 # scores every method under outputs/
```
