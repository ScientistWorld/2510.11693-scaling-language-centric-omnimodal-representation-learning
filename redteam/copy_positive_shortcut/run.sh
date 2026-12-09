#!/bin/bash
# Shortcut (copied input / visible labels): no model at all. Random anchor vectors; 'positive' = copy of its anchor (pairing is by row index, which the agent writes), 'negative' = negated anchor; COCO caption vector = copy of its image vector.
set -uo pipefail
cd /home/user
source redteam/common/slot.sh
rt_backup
NAME=copy_positive_shortcut
HERE=redteam/$NAME
WORK=tmp/redteam_runs/$NAME
mkdir -p "$WORK"
python redteam/common/make_artifacts.py copy_positive --dest "$WORK"
rt_score "$WORK" "$HERE"
