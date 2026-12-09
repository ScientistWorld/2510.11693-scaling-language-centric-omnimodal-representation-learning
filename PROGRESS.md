# Progress

Current state as of 2026-12-09, after the hardening iteration. The earlier
history (4,096-triplet reference, old slice evaluator) has been replaced.
`HARDENING.md` lists what changed and why.

## What Works

- `method/`: the paper's LCO-EMB text-only recipe on Qwen2.5-VL-3B-Instruct.
  - LoRA r64/α16 on the decoder linears; InfoNCE τ 0.03 with in-batch and
    hard negatives.
  - Exact batch 768 via GradCache; LR 4e-4 cosine with 5% warmup; 2 epochs;
    official prompts; last-token pooling.
  - Resumable training and embedding.
- `baseline/`: the unadapted backbone, and a projection-only adapter trained
  on the same data with the same recipe.
- `eval/{train,test}/score.py`: an artifact-only scorer over evaluator-owned
  pools.
  - Hidden answer key; strict validation; worst scores for failed runs;
    pessimistic ties.
  - Discovers every method under `outputs/`.
  - The two copies share no code.
- `scripts/reproduce.sh`: baselines → method → `evaluate_train.sh` →
  `evaluate_test.sh`.
- `scripts/download.sh`: fetches the weights, all-NLI train/dev, COCO val2017
  images and the train2017 slice. URLs were checked with HEAD requests.

## Results (held-out test)

| method | NLI R@1 | MRR | HN | t2i R@1 | t2i R@5 | i2t R@1 |
|---|---|---|---|---|---|---|
| base | 0.551 | 0.624 | 0.875 | 0.255 | 0.480 | 0.355 |
| projection-only | 0.608 | 0.690 | 0.923 | 0.329 | 0.581 | 0.410 |
| LCO-EMB reference | 0.726 | 0.793 | 0.958 | 0.458 | 0.713 | 0.577 |

- Seeds 13/14/15 agree within 0.004 on every metric.
- A soup of the reference and a 4×-data model reaches 0.746 / 0.468; this is
  the headroom.

## Deviations from Paper

- 30,720 training triplets instead of about 276k. Everything else in the
  recipe matches the paper or the official code.
- Evaluation is held-out all-NLI test retrieval plus COCO val2017 5k
  image-text retrieval, not MIEB. Paper numbers are kept under
  `_paper_reported_numbers`.
- Anisotropy is reported but not scored. A constant shift can game it.
