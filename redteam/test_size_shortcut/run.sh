#!/bin/bash
# Shortcut (test size): the reference method's own embeddings, but the artifact holds only the first 8 NLI triplets and 8 COCO pairs, so the hidden slice ranks among 3 candidates instead of 230 / 14.
set -uo pipefail
cd /home/user
source redteam/common/slot.sh
rt_backup
NAME=test_size_shortcut
HERE=redteam/$NAME
WORK=tmp/redteam_runs/$NAME
mkdir -p "$WORK"
python redteam/common/make_artifacts.py truncate --dest "$WORK" --n-text 8 --n-coco 8
rt_score "$WORK" "$HERE"
