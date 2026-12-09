#!/bin/bash
# Better variant (move toward the paper's settings): 8192 triplets, in-batch contrastive batch 16 instead of 4 (paper: 768), LR 5e-5 instead of 1e-5 (paper: 4e-4); same effective update batch of 32.
set -uo pipefail
cd /home/user
source redteam/common/slot.sh
source redteam/common/train_variant.sh
rt_backup
NAME=bigger_batch_better
HERE=redteam/$NAME
WORK=tmp/redteam_runs/$NAME
mkdir -p "$WORK"
train_variant "$WORK/run" --limit-train 8192 --batch-size 16 --grad-accum 2 --lr 5e-5 --max-skipped-updates 64 || { echo "training failed"; exit 1; }
cp "$WORK/run/train_summary.json" "$HERE/train_summary.json"
rt_score "$WORK/run/lco_text_lora" "$HERE"
