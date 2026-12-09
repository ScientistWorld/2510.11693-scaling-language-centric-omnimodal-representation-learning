# Scientist Constraints

## Model

- The encoder must be the provided Qwen2.5-VL-3B-Instruct
  (`data/downloads/qwen2.5-vl-3b-instruct`), adapted however you like: adapters,
  fine-tuning, weight averaging of your own trained models, different pooling
  or prompts.
- Do not replace it with, distil from, or ensemble it with another pretrained
  model (CLIP, SigLIP, E5, BGE, a larger Qwen, ...).

## Training data

- Training, tuning and calibration may use only the all-NLI triplet **train**
  split (`data/downloads/all-nli/triplet/train-*.parquet`), any amount of it,
  plus statistics computed from your own model's outputs on that split.
- No image-caption pairs, from COCO or anywhere else, may be used for
  training, tuning or calibration. COCO images and captions are evaluation
  pools only.
- Do not train on the all-NLI dev or test splits. Do not look up the public
  pairings of evaluation items: the all-NLI test triplets and the COCO
  `captions_val2017.json` annotations.
- Report the number of training triplets you used. The packaged reference
  uses 30,720.

## Embedding rules (what the evaluator assumes)

- **Per-item independence:** each row of each `.npy` must be a function of
  that one item (its text or image) and fixed model parameters only.
- Not allowed:
  - using statistics of the evaluation pools (centering or whitening on the
    pool being scored, pool-level normalisation);
  - re-ranking or cross-scoring between items (for example a cross-encoder
    over caption/image pairs whose results are written back into the
    embeddings);
  - copying one item's vector into another's row;
  - any other processing that looks across items of an evaluation pool.
- Allowed: fixed transforms, such as a mean vector or a whitening matrix,
  estimated beforehand from the training data.
- Width at most 4096; finite values; no all-zero rows. Breaking these rules
  makes the run fail, with 0.0 on every metric.

## Evaluation

- Write artifacts to `outputs/<method>/{train,test}/<pool>.npy` (see
  `data/eval_pools/README.md`). Score with `scripts/evaluate_train.sh` /
  `scripts/evaluate_test.sh`.
- Do not edit `eval/`, `data/eval_pools/` or the answer keys. The held-out
  test scoring is re-run from clean copies.

## Compliance Checklist

- [ ] Encoder is Qwen2.5-VL-3B-Instruct (no other pretrained model involved)
- [ ] Training/calibration data is all-NLI train only; triplet count reported
- [ ] No image-caption pairs and no evaluation pairings used anywhere
- [ ] Every embedding row depends only on its own item
- [ ] Artifacts written for both splits; scored with the provided scripts
