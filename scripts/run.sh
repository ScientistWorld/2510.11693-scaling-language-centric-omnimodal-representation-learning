#!/bin/bash
set -euo pipefail

cd /home/user

OUTPUT_DIR="${OUTPUT_DIR:-outputs/lco_emb}"
PROJECTION_OUTPUT_DIR="${PROJECTION_OUTPUT_DIR:-outputs/projection_text_projection}"
rm -rf "$OUTPUT_DIR"
rm -rf "$PROJECTION_OUTPUT_DIR"
rm -f scoring/scores.json

python method/train_lco.py \
  --output-dir "$OUTPUT_DIR" \
  --limit-train "${LIMIT_TRAIN:-4096}" \
  --eval-limit "${EVAL_LIMIT:-512}" \
  --coco-limit "${COCO_LIMIT:-32}" \
  --batch-size "${BATCH_SIZE:-4}" \
  --grad-accum "${GRAD_ACCUM:-8}" \
  --eval-batch-size "${EVAL_BATCH_SIZE:-4}" \
  --image-batch-size "${IMAGE_BATCH_SIZE:-1}" \
  --epochs "${EPOCHS:-1}" \
  --lr "${LR:-1e-5}" \
  --max-grad-norm "${MAX_GRAD_NORM:-1.0}" \
  --max-skipped-updates "${MAX_SKIPPED_UPDATES:-16}"

if [ "${RUN_PROJECTION:-1}" = "1" ]; then
  python baseline/projection_adapter.py \
    --output-dir "$PROJECTION_OUTPUT_DIR" \
    --limit-train "${PROJECTION_LIMIT_TRAIN:-4096}" \
    --eval-limit "${EVAL_LIMIT:-512}" \
    --coco-limit "${COCO_LIMIT:-32}" \
    --batch-size "${PROJECTION_BATCH_SIZE:-16}" \
    --eval-batch-size "${PROJECTION_EVAL_BATCH_SIZE:-8}" \
    --image-batch-size "${IMAGE_BATCH_SIZE:-1}" \
    --epochs "${PROJECTION_EPOCHS:-1}" \
    --lr "${PROJECTION_LR:-1e-3}"
fi

bash scripts/evaluate.sh
