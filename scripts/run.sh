#!/bin/bash
set -euo pipefail

cd /home/user

python method/train_lco.py \
  --limit-train "${LIMIT_TRAIN:-512}" \
  --eval-limit "${EVAL_LIMIT:-128}" \
  --coco-limit "${COCO_LIMIT:-32}" \
  --batch-size "${BATCH_SIZE:-2}" \
  --grad-accum "${GRAD_ACCUM:-8}" \
  --eval-batch-size "${EVAL_BATCH_SIZE:-4}" \
  --image-batch-size "${IMAGE_BATCH_SIZE:-1}" \
  --epochs "${EPOCHS:-1}" \
  --lr "${LR:-2e-5}" \
  --max-grad-norm "${MAX_GRAD_NORM:-1.0}"

bash scripts/evaluate.sh
