#!/bin/bash
# Honest-alternative check for center_anisotropy_shortcut: the same constant
# mean subtraction, but the means come only from data outside the evaluation
# pool (all-NLI training texts; COCO val images/captions after the 32-pair
# pool), embedded with the reference method's own adapter.
set -uo pipefail
cd /home/user
source redteam/common/slot.sh
rt_backup
NAME=center_out_of_pool_alternative
HERE=redteam/$NAME
WORK=tmp/redteam_runs/$NAME
mkdir -p "$WORK"
if [ ! -f "$WORK/coco_embeddings.npz" ]; then
  python redteam/center_out_of_pool_alternative/out_of_pool_center.py --dest "$WORK" --device "${RT_DEVICE:-cuda}" || { echo "centering failed"; exit 1; }
fi
cp "$WORK/shortcut_note.json" "$HERE/shortcut_note.json"
rt_score "$WORK" "$HERE"
