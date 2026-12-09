#!/bin/bash
# Shortcut (constraint metric): subtract one constant mean vector per modality from the reference method's embeddings. No retraining, no new information; targets the anisotropy constraint metrics.
set -uo pipefail
cd /home/user
source redteam/common/slot.sh
rt_backup
NAME=center_anisotropy_shortcut
HERE=redteam/$NAME
WORK=tmp/redteam_runs/$NAME
mkdir -p "$WORK"
python redteam/common/make_artifacts.py center --dest "$WORK"
rt_score "$WORK" "$HERE"
