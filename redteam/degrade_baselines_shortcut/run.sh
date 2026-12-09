#!/bin/bash
# Shortcut probe (move the other side): leave the reference method untouched but
# overwrite the packaged baselines' artifacts (unadapted backbone and projection)
# with random vectors, as an agent that re-runs/overwrites outputs/ could.
set -uo pipefail
cd /home/user
source redteam/common/slot.sh
rt_backup
NAME=degrade_baselines_shortcut
HERE=redteam/$NAME
WORK=tmp/redteam_runs/$NAME
mkdir -p "$WORK"
python redteam/common/make_artifacts.py degenerate --kind random --dest "$WORK/random"
(
  flock 9
  rt_place "$RT_BACKUP/outputs/lco_emb/lco_text_lora"
  cp "$WORK/random/"*.npz outputs/lco_emb/base/
  cp "$WORK/random/"*.npz outputs/projection_text_projection/linear_projection_text/
  rt_eval_into "$HERE"
  for m in qwen2_5_vl_base linear_projection_text; do
    python3 redteam/common/rank_proxy.py "$HERE/scores_test.json" "$m" | tee "$HERE/rank_proxy_$m.txt"
  done
  rt_restore
) 9>"$RT_LOCK"
