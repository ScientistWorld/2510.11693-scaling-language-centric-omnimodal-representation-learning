#!/bin/bash
set -euo pipefail

cd /home/user

OUTPUT_DIR="${OUTPUT_DIR:-outputs/lco_emb}"
PROJECTION_OUTPUT_DIR="${PROJECTION_OUTPUT_DIR:-outputs/projection_text_projection}"
SCALEUP_OUTPUT_DIR="${SCALEUP_OUTPUT_DIR:-outputs/lco_emb_scaleup}"
rm -rf "$PROJECTION_OUTPUT_DIR"
rm -f scoring/scores.json

RUN_METHOD="${RUN_METHOD:-auto}"
if [ "$RUN_METHOD" = "auto" ]; then
  if [ -f "$OUTPUT_DIR/base/metrics.json" ] && [ -f "$OUTPUT_DIR/lco_text_lora/metrics.json" ]; then
    RUN_METHOD=0
  else
    RUN_METHOD=1
  fi
fi

if [ "$RUN_METHOD" = "1" ]; then
  rm -rf "$OUTPUT_DIR"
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
else
  echo "Reusing existing LCO artifacts in $OUTPUT_DIR"
fi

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

RUN_SCALEUP="${RUN_SCALEUP:-auto}"
if [ "$RUN_SCALEUP" = "auto" ]; then
  if [ -f "$OUTPUT_DIR/lco_text_lora/metrics.json" ] \
    && [ -f "$PROJECTION_OUTPUT_DIR/linear_projection_text/metrics.json" ] \
    && [ ! -f "$SCALEUP_OUTPUT_DIR/lco_text_lora/metrics.json" ]; then
    RUN_SCALEUP=1
  else
    RUN_SCALEUP=0
  fi
fi

if [ "$RUN_SCALEUP" = "1" ]; then
  rm -rf "$SCALEUP_OUTPUT_DIR"
  python method/train_lco.py \
    --output-dir "$SCALEUP_OUTPUT_DIR" \
    --limit-train "${SCALEUP_LIMIT_TRAIN:-8192}" \
    --eval-limit "${SCALEUP_EVAL_LIMIT:-512}" \
    --coco-limit "${SCALEUP_COCO_LIMIT:-32}" \
    --batch-size "${SCALEUP_BATCH_SIZE:-4}" \
    --grad-accum "${SCALEUP_GRAD_ACCUM:-16}" \
    --eval-batch-size "${SCALEUP_EVAL_BATCH_SIZE:-4}" \
    --image-batch-size "${IMAGE_BATCH_SIZE:-1}" \
    --epochs "${SCALEUP_EPOCHS:-2}" \
    --lr "${SCALEUP_LR:-1e-5}" \
    --max-grad-norm "${SCALEUP_MAX_GRAD_NORM:-1.0}" \
    --max-skipped-updates "${SCALEUP_MAX_SKIPPED_UPDATES:-64}"

  python eval/score_artifacts.py \
    --base-dir "$SCALEUP_OUTPUT_DIR/base" \
    --lco-dir "$SCALEUP_OUTPUT_DIR/lco_text_lora" \
    --projection-dir "$PROJECTION_OUTPUT_DIR/linear_projection_text" \
    --output scoring/scores_scaleup.json
fi
