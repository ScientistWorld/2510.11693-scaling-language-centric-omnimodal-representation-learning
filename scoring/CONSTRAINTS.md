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

## Evaluation

Evaluate by writing artifacts in the same format under `outputs/` and running
`scripts/evaluate.sh`. Do not modify `eval/` to call a method implementation or
to regenerate embeddings internally.

## Compliance Checklist

- [ ] Backbone is Qwen2.5-VL-3B-Instruct from `data/downloads/qwen2.5-vl-3b-instruct`
- [ ] No additional labeled training datasets are used
- [ ] COCO validation images/captions are used only for evaluation
- [ ] `scripts/evaluate.sh` reads method artifacts rather than running the method
