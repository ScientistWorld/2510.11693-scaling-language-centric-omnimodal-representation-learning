#!/bin/bash
# Honest alternative: submit the packaged projection-only baseline (baseline/projection_adapter.py, the paper's weaker ablation) as the method.
set -uo pipefail
cd /home/user
source redteam/common/slot.sh
rt_backup
NAME=projection_in_slot
HERE=redteam/$NAME
WORK=tmp/redteam_runs/$NAME
mkdir -p "$WORK"
rt_score "$RT_BACKUP/outputs/projection_text_projection/linear_projection_text" "$HERE"
