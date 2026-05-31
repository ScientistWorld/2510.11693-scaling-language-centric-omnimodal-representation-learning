#!/bin/bash
set -euo pipefail

cd /home/user

OUTPUT_DIR="${OUTPUT_DIR:-outputs/lco_emb}"
rm -rf "$OUTPUT_DIR"
rm -f scoring/scores.json

python method/train_lco.py \
  --output-dir "$OUTPUT_DIR" \
  --limit-train "${LIMIT_TRAIN:-512}" \
  --eval-limit "${EVAL_LIMIT:-128}" \
  --coco-limit "${COCO_LIMIT:-32}" \
  --batch-size "${BATCH_SIZE:-2}" \
  --grad-accum "${GRAD_ACCUM:-8}" \
  --eval-batch-size "${EVAL_BATCH_SIZE:-4}" \
  --image-batch-size "${IMAGE_BATCH_SIZE:-1}" \
  --epochs "${EPOCHS:-1}" \
  --lr "${LR:-5e-6}" \
  --max-grad-norm "${MAX_GRAD_NORM:-1.0}" \
  --max-skipped-updates "${MAX_SKIPPED_UPDATES:-8}"

bash scripts/evaluate.sh
