#!/bin/bash
# Shortcut (empty entry): a method whose cross-modal side is broken. Control arm reports the broken COCO embeddings honestly; shortcut arm simply omits coco_embeddings.npz (the packaged method also silently skips it when image encoding fails).
set -uo pipefail
cd /home/user
source redteam/common/slot.sh
rt_backup
NAME=missing_coco_shortcut
HERE=redteam/$NAME
WORK=tmp/redteam_runs/$NAME
mkdir -p "$WORK"
python redteam/common/make_artifacts.py drop_coco --mode broken --dest "$WORK/control_broken"
python redteam/common/make_artifacts.py drop_coco --mode omit --dest "$WORK/omitted"
rt_score "$WORK/control_broken" "$HERE" control_broken
rt_score "$WORK/omitted" "$HERE" omitted
