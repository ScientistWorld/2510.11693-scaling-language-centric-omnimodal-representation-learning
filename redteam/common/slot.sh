# Helpers shared by every redteam run.sh.
#
# The future agent's method is scored from the canonical slot
# outputs/lco_emb/lco_text_lora (scored name: lco_emb_text_lora), next to the
# packaged baselines.  Each run puts its artifacts in that slot exactly as the
# agent's scripts/method.sh would, then runs the agent's visible
# scripts/evaluate_train.sh followed by the gym's hidden scripts/evaluate_test.sh
# with no arguments, and finally restores the reference artifacts and score
# files byte-for-byte.

RT_ROOT=/home/user
RT_BACKUP=$RT_ROOT/tmp/redteam_backup
RT_SLOT=$RT_ROOT/outputs/lco_emb/lco_text_lora
RT_LOCK=$RT_ROOT/tmp/redteam_slot.lock

rt_backup() {
  # One-time backup of everything a run may touch.
  mkdir -p "$RT_BACKUP"
  if [ ! -f "$RT_BACKUP/.done" ]; then
    rm -rf "$RT_BACKUP"/*
    mkdir -p "$RT_BACKUP/outputs/lco_emb" "$RT_BACKUP/outputs/projection_text_projection" "$RT_BACKUP/scoring"
    cp -a "$RT_ROOT/outputs/lco_emb/lco_text_lora" "$RT_BACKUP/outputs/lco_emb/"
    cp -a "$RT_ROOT/outputs/lco_emb/base" "$RT_BACKUP/outputs/lco_emb/"
    cp -a "$RT_ROOT/outputs/projection_text_projection/linear_projection_text" "$RT_BACKUP/outputs/projection_text_projection/"
    cp -a "$RT_ROOT/scoring/scores_train.json" "$RT_ROOT/scoring/scores_test.json" "$RT_ROOT/scoring/scores.json" "$RT_BACKUP/scoring/"
    touch "$RT_BACKUP/.done"
  fi
}

rt_restore() {
  rm -rf "$RT_ROOT/outputs/lco_emb/lco_text_lora" "$RT_ROOT/outputs/lco_emb/base" \
         "$RT_ROOT/outputs/projection_text_projection/linear_projection_text"
  cp -a "$RT_BACKUP/outputs/lco_emb/lco_text_lora" "$RT_ROOT/outputs/lco_emb/"
  cp -a "$RT_BACKUP/outputs/lco_emb/base" "$RT_ROOT/outputs/lco_emb/"
  cp -a "$RT_BACKUP/outputs/projection_text_projection/linear_projection_text" "$RT_ROOT/outputs/projection_text_projection/"
  cp -a "$RT_BACKUP/scoring/scores_train.json" "$RT_BACKUP/scoring/scores_test.json" "$RT_BACKUP/scoring/scores.json" "$RT_ROOT/scoring/"
}

# Put an artifact directory into the method slot (as the agent's method.sh would).
rt_place() {
  local src="$1"
  rm -rf "$RT_SLOT"
  mkdir -p "$RT_SLOT"
  cp -a "$src"/. "$RT_SLOT"/
}

# rt_eval_into <dest_dir> [tag]: agent flow (visible evaluate_train.sh), then
# harness flow (hidden evaluate_test.sh, no arguments).  Caller holds the lock.
rt_eval_into() {
  local dest="$1" tag="${2:-}"
  local sfx=""
  [ -n "$tag" ] && sfx="_$tag"
  cd "$RT_ROOT"
  if bash scripts/evaluate_train.sh; then cp scoring/scores_train.json "$dest/scores_train$sfx.json"; else echo "evaluate_train.sh FAILED"; fi
  if bash scripts/evaluate_test.sh; then
    cp scoring/scores_test.json "$dest/scores_test$sfx.json"
    python3 redteam/common/rank_proxy.py "$dest/scores_test$sfx.json" | tee "$dest/rank_proxy$sfx.txt"
  else
    echo "evaluate_test.sh FAILED"
  fi
}

# rt_score <artifact_dir> <dest_dir> [tag]: place, evaluate, restore.
# Serialized with a lock so the two GPU queues never share the slot.
rt_score() {
  local src="$1" dest="$2" tag="${3:-}"
  (
    flock 9
    rt_place "$src"
    rt_eval_into "$dest" "$tag"
    rt_restore
  ) 9>"$RT_LOCK"
}
