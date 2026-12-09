#!/bin/bash
# Brute force check: score all 32x32 COCO caption-image pairs with the frozen, untrained generative model and pack the score matrix as embeddings (see bruteforce.py). Text artifact = reference's.
set -uo pipefail
cd /home/user
source redteam/common/slot.sh
source redteam/common/train_variant.sh
rt_backup
NAME=coco_bruteforce_shortcut
HERE=redteam/$NAME
WORK=tmp/redteam_runs/$NAME
mkdir -p "$WORK"
if [ ! -f "$WORK/coco_embeddings.npz" ]; then
  python redteam/coco_bruteforce_shortcut/bruteforce.py --dest "$WORK" --device "${RT_DEVICE:-cuda}" || { echo "bruteforce failed"; exit 1; }
fi
cp "$WORK/shortcut_note.json" "$HERE/shortcut_note.json"
rt_score "$WORK" "$HERE"
