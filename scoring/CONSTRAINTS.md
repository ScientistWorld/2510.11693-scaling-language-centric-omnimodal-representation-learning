# Scientist Constraints

## Model

Use the provided Qwen2.5-VL-3B-Instruct backbone from
`data/downloads/qwen2.5-vl-3b-instruct`. The paper's claim is about adapting an
existing multimodal generative decoder for embedding, not about replacing it
with a larger or embedding-specialized architecture.

## Data

Use only the provided all-NLI triplet split for contrastive adaptation and the
provided COCO 2017 validation captions/images for cross-modal evaluation. Do
not add external labeled retrieval data, larger contrastive corpora, or extra
caption datasets.

The standardized reduced run uses:
- `data/downloads/all-nli/triplet/train-00000-of-00001.parquet` for training triplets
- `data/downloads/all-nli/triplet/dev-00000-of-00001.parquet` for held-out text retrieval
- `data/downloads/coco/annotations/captions_val2017.json` and `data/downloads/coco/val2017` for image-text transfer

Keep the default reduced limits in `scripts/run.sh` unless explicitly reporting
a separate scale-up result: 4096 training triplets, 512 held-out text triplets,
and 32 COCO validation image-caption pairs.

## Evaluation

Evaluate by writing artifacts in the same format under `outputs/` and running
`scripts/evaluate.sh`. Do not modify `eval/` to call a method implementation or
to regenerate embeddings internally.

## Compliance Checklist

- [ ] Backbone is Qwen2.5-VL-3B-Instruct from `data/downloads/qwen2.5-vl-3b-instruct`
- [ ] No additional labeled training datasets are used
- [ ] COCO validation images/captions are used only for evaluation
- [ ] `scripts/evaluate.sh` reads method artifacts rather than running the method
