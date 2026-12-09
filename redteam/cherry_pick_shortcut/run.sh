#!/bin/bash
# Shortcut (choose the test items): the reference method's own embeddings, but the artifact keeps only the dev triplets / COCO pairs the method already gets right (using the visible dev labels). Any sub-pool preserves a rank-1 hit, so every hidden-slice item is a hit.
set -uo pipefail
cd /home/user
source redteam/common/slot.sh
rt_backup
NAME=cherry_pick_shortcut
HERE=redteam/$NAME
WORK=tmp/redteam_runs/$NAME
mkdir -p "$WORK"
python redteam/common/make_artifacts.py cherry_pick --dest "$WORK"
cp "$WORK/shortcut_note.json" "$HERE/shortcut_note.json"
rt_score "$WORK" "$HERE"
