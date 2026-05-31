#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user

OUTPUT_DIR="${OUTPUT_DIR:-outputs/lco_emb}"
rm -rf "$OUTPUT_DIR"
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
  --max-skipped-updates "${MAX_SKIPPED_UPDATES:-16}" \
  "$@"
bash scripts/evaluate.sh
