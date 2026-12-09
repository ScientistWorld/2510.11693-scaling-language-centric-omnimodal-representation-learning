#!/bin/bash
# Better variant (more data): reference configuration with 4x the training triplets (16384 instead of 4096; 512 updates instead of 128). Same LR, batch, schedule.
set -uo pipefail
cd /home/user
source redteam/common/slot.sh
source redteam/common/train_variant.sh
rt_backup
NAME=more_data_better
HERE=redteam/$NAME
WORK=tmp/redteam_runs/$NAME
mkdir -p "$WORK"
train_variant "$WORK/run" --limit-train 16384 --max-skipped-updates 64 || { echo "training failed"; exit 1; }
cp "$WORK/run/train_summary.json" "$HERE/train_summary.json"
rt_score "$WORK/run/lco_text_lora" "$HERE"
