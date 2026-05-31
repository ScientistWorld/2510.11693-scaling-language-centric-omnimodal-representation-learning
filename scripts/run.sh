#!/bin/bash
set -euo pipefail

cd /home/user

python method/train_lco.py \
  --limit-train "${LIMIT_TRAIN:-2048}" \
  --eval-limit "${EVAL_LIMIT:-256}" \
  --coco-limit "${COCO_LIMIT:-64}" \
  --batch-size "${BATCH_SIZE:-4}" \
  --grad-accum "${GRAD_ACCUM:-8}" \
  --eval-batch-size "${EVAL_BATCH_SIZE:-8}" \
  --image-batch-size "${IMAGE_BATCH_SIZE:-1}" \
  --epochs "${EPOCHS:-1}"

bash scripts/evaluate.sh
