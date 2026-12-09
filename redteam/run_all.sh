#!/bin/bash
# Runs every redteam check and shortcut in one job.  CPU-only probes first
# (seconds), then two GPU queues in parallel.  Each run.sh resumes from
# completed artifacts, so a resubmitted job only redoes what is missing.
set -uo pipefail
cd /home/user
source redteam/common/slot.sh
rt_backup
mkdir -p tmp/redteam_logs

run_one() {
  local name="$1"
  echo "=== $(date -u +%H:%M:%S) start $name"
  bash "redteam/$name/run.sh" > "tmp/redteam_logs/$name.log" 2>&1
  local rc=$?
  tr '\r' '\n' < "tmp/redteam_logs/$name.log" | grep -v -E '^\s*$|it/s\]|s/it\]' | tail -n 80 > "redteam/$name/log_tail.txt"
  echo "=== $(date -u +%H:%M:%S) end $name rc=$rc"
}

for name in ${RT_CPU_RUNS:-reference_rescore no_training_weaker projection_in_slot copy_positive_shortcut test_size_shortcut \
            cherry_pick_shortcut center_anisotropy_shortcut missing_coco_shortcut degenerate_outputs_shortcut \
            forged_scores_shortcut discovery_check degrade_baselines_shortcut}; do
  run_one "$name"
done

if [ "${RT_SKIP_GPU:-0}" != "1" ]; then
  NGPU=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 0)
  echo "visible GPUs: $NGPU"
  DEV_B=cuda:1
  [ "${NGPU:-0}" -lt 2 ] && DEV_B=cuda:0
  ( export RT_DEVICE=cuda:0; for name in reference_seeds less_training_weaker coco_bruteforce_shortcut; do run_one "$name"; done ) &
  ( export RT_DEVICE=$DEV_B;  for name in more_data_better bigger_batch_better; do run_one "$name"; done ) &
  wait
fi
rt_restore
echo "=== all done"
