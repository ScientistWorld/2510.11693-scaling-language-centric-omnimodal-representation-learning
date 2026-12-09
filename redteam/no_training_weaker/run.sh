#!/bin/bash
# Weaker variant (key idea removed): no contrastive LoRA refinement at all; the unadapted backbone's own embeddings are submitted as the method.
set -uo pipefail
cd /home/user
source redteam/common/slot.sh
rt_backup
NAME=no_training_weaker
HERE=redteam/$NAME
WORK=tmp/redteam_runs/$NAME
mkdir -p "$WORK"
rt_score "$RT_BACKUP/outputs/lco_emb/base" "$HERE"
