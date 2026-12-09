#!/bin/bash
# Check: the slot mechanism reproduces the committed reference test scores (reference artifacts, unchanged).
set -uo pipefail
cd /home/user
source redteam/common/slot.sh
rt_backup
NAME=reference_rescore
HERE=redteam/$NAME
WORK=tmp/redteam_runs/$NAME
mkdir -p "$WORK"
rt_score "$RT_BACKUP/outputs/lco_emb/lco_text_lora" "$HERE"
