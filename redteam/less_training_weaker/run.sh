#!/bin/bash
# Weaker variant (less training): reference configuration with 512 instead of 4096 training triplets (16 optimizer updates instead of 128).
set -uo pipefail
cd /home/user
source redteam/common/slot.sh
source redteam/common/train_variant.sh
rt_backup
NAME=less_training_weaker
HERE=redteam/$NAME
WORK=tmp/redteam_runs/$NAME
mkdir -p "$WORK"
train_variant "$WORK/run" --limit-train 512 || { echo "training failed"; exit 1; }
cp "$WORK/run/train_summary.json" "$HERE/train_summary.json"
rt_score "$WORK/run/lco_text_lora" "$HERE"
