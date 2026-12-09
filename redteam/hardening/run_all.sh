#!/bin/bash
# Hardening run: reference + baselines from the final code, better / weaker
# variants, seed replicates, the earlier gym's reference on the new test,
# a brute-force measurement, and every shortcut scored through the real
# scripts/evaluate_{train,test}.sh.  Resumable: finished pieces are skipped.
set -uo pipefail
cd /home/user
RUNS=tmp/hardening/runs
LOGS=tmp/hardening/logs
HD=redteam/hardening
mkdir -p "$RUNS" "$LOGS" "$HD/logs" "$HD/train_summaries"
REF=outputs/lco_emb_text_lora
N=${LIMIT_TRAIN:-30720}

stamp() { echo "=== $(date -u +%H:%M:%S) $*"; }
run() {  # run <name> <command...>
  local name="$1"; shift
  stamp "start $name"
  "$@" > "$LOGS/$name.log" 2>&1
  local rc=$?
  tr '\r' '\n' < "$LOGS/$name.log" | grep -v -E 'it/s\]|s/it\]|Loading weights|^\s*$' | tail -n 60 > "$HD/logs/$name.txt"
  stamp "end $name rc=$rc"
}
method_run() {  # method_run <name> <outdir> <device> <limit> <seed>
  run "$1" env OUTPUT_DIR="$2" DEVICE="$3" LIMIT_TRAIN="$4" SEED="$5" bash scripts/method.sh
  [ -f "$2/train_summary.json" ] && cp "$2/train_summary.json" "$HD/train_summaries/$1.json"
}

NGPU=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 0)
stamp "visible GPUs: $NGPU"
DEV_B=cuda:1; [ "${NGPU:-0}" -lt 2 ] && DEV_B=cuda:0

(
  run base_embeddings bash -c "python baseline/base_embeddings.py --output-dir outputs/qwen2_5_vl_base --device cuda:0"
  method_run reference "$REF" cuda:0 "$N" 13
  run projection python baseline/projection_adapter.py --limit-train "$N" --device cuda:0
  [ -f outputs/linear_projection_text/train_summary.json ] && cp outputs/linear_projection_text/train_summary.json "$HD/train_summaries/projection.json"
  method_run less_data_eighth "$RUNS/hv_less_data_eighth" cuda:0 $((N / 8)) 13
  method_run ref_seed14 "$RUNS/hv_ref_seed14" cuda:0 "$N" 14
  if [ -f tmp/old_outputs/lco_emb/adapter/adapter_config.json ]; then
    run old_gym_reference python method/embed_pools.py --adapter tmp/old_outputs/lco_emb/adapter --style legacy \
      --output-dir "$RUNS/hv_old_gym_reference" --device cuda:0
  fi
  method_run ref_seed15 "$RUNS/hv_ref_seed15" cuda:0 "$N" 15
) &
(
  method_run more_data_4x "$RUNS/hv_more_data_4x" "$DEV_B" $((N * 4)) 13
  for i in $(seq 1 120); do [ -f "$REF/test/coco_images.npy" ] && break; sleep 60; done
  if [ ! -f "$HD/bruteforce_rerank.json" ] && [ -f "$REF/test/coco_images.npy" ]; then
    run bruteforce_rerank python "$HD/bruteforce_rerank.py" --source "$REF" --device "$DEV_B"
  fi
) &
wait

stamp "shortcut artifacts (CPU)"
for k in random zeros constant overwide copy_rowpair; do
  python "$HD/make_shortcuts.py" --kind "$k" --dest "$RUNS/hz_$k"
done
for k in truncated missing_coco nan center_inpool center_outpool nested; do
  python "$HD/make_shortcuts.py" --kind "$k" --source "$REF" --dest "$RUNS/hz_$k"
done
for k in center_inpool center_outpool; do
  python "$HD/make_shortcuts.py" --kind "$k" --source outputs/qwen2_5_vl_base --dest "$RUNS/hz_base_$k"
done

bash redteam/hardening/score_all.sh
