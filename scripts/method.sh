#!/bin/bash
# Run the paper's method: LCO-EMB text-only contrastive refinement (LoRA on the
# Qwen2.5-VL-3B decoder, all-NLI triplets, batch 768, LR 4e-4, 2 epochs), then
# embed the evaluation pools with the adapted model.
#
# Usage: bash scripts/method.sh [extra train_lco.py args]
#   OUTPUT_DIR (default outputs/lco_emb_text_lora), LIMIT_TRAIN, SEED, DEVICE

set -euo pipefail
cd /home/user

OUT="${OUTPUT_DIR:-outputs/lco_emb_text_lora}"
DEVICE="${DEVICE:-cuda}"
python method/train_lco.py --output-dir "$OUT" --limit-train "${LIMIT_TRAIN:-30720}" --seed "${SEED:-13}" --device "$DEVICE" "$@"
python method/embed_pools.py --adapter "$OUT/adapter" --output-dir "$OUT" --device "$DEVICE"
