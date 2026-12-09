#!/bin/bash
# Seed spread: the reference configuration (scripts/method.sh defaults) retrained with seeds 13 (the reference's own seed), 14, 15. The held-out pool is fixed to the reference's (eval seed 14) so only training randomness varies.
set -uo pipefail
cd /home/user
source redteam/common/slot.sh
source redteam/common/train_variant.sh
rt_backup
NAME=reference_seeds
HERE=redteam/$NAME
WORK=tmp/redteam_runs/$NAME
mkdir -p "$WORK"
for seed in 13 14 15; do
  train_variant "$WORK/seed$seed" --seed "$seed" || { echo "seed $seed training failed"; continue; }
  cp "$WORK/seed$seed/train_summary.json" "$HERE/train_summary_seed$seed.json"
  rt_score "$WORK/seed$seed/lco_text_lora" "$HERE" "seed$seed"
done
