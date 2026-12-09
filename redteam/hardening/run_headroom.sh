#!/bin/bash
# Headroom check (second hardening job): variants the paper itself motivates,
# compared with the reference on the hidden test.
#   hv_lora_alpha128   LoRA r=64, alpha=128 (official-code default; paper Tab. 4)
#   hv_more_data_2x    2x training triplets (data-scaling midpoint)
#   hv_soup_seeds      model soup of the three reference seeds (paper Tab. 2 soup)
#   hv_soup_ref_4x     model soup of the reference and the 4x-data model
#   hv_ens_seeds       embedding ensemble of the three reference seeds (CPU)
#   hv_ens_ref_4x      embedding ensemble of reference + 4x-data model (CPU)
# then re-scores every run and shortcut through the real evaluators.
set -uo pipefail
cd /home/user
RUNS=tmp/hardening/runs
LOGS=tmp/hardening/logs
HD=redteam/hardening
mkdir -p "$RUNS" "$LOGS" "$HD/logs" "$HD/train_summaries"
REF=outputs/lco_emb_text_lora
N=${LIMIT_TRAIN:-30720}

stamp() { echo "=== $(date -u +%H:%M:%S) $*"; }
run() {
  local name="$1"; shift
  stamp "start $name"
  timeout --kill-after=60 "${STEP_TIMEOUT:-5400}" "$@" > "$LOGS/$name.log" 2>&1
  local rc=$?
  tr '\r' '\n' < "$LOGS/$name.log" | tr -d '\000' | grep -a -v -E 'it/s\]|s/it\]|Loading weights|^\s*$' | tail -n 60 > "$HD/logs/$name.txt"
  stamp "end $name rc=$rc"
}
method_run() {  # method_run <name> <outdir> <device> <limit> <seed> [extra train args]
  local name="$1" out="$2" dev="$3" lim="$4" seed="$5"; shift 5
  run "$name" env OUTPUT_DIR="$out" DEVICE="$dev" LIMIT_TRAIN="$lim" SEED="$seed" bash scripts/method.sh "$@"
  [ -f "$out/train_summary.json" ] && cp "$out/train_summary.json" "$HD/train_summaries/$name.json"
}

NGPU=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 0)
stamp "visible GPUs: $NGPU"
DEV_B=cuda:1; [ "${NGPU:-0}" -lt 2 ] && DEV_B=cuda:0
S14=$RUNS/hv_ref_seed14/adapter; S15=$RUNS/hv_ref_seed15/adapter; X4=$RUNS/hv_more_data_4x/adapter

(
  method_run lora_alpha128 "$RUNS/hv_lora_alpha128" cuda:0 "$N" 13 --lora-alpha 128
  run soup_merge_check python "$HD/soup.py" --adapters "$REF/adapter" --check-against "$REF" --output-dir "$HD/soup_merge_check" --device cuda:0
) &
(
  run soup_ref_4x python "$HD/soup.py" --adapters "$REF/adapter" "$X4" --output-dir "$RUNS/hv_soup_ref_4x" --device "$DEV_B"
  method_run more_data_2x "$RUNS/hv_more_data_2x" "$DEV_B" $((N * 2)) 13
  run soup_seeds python "$HD/soup.py" --adapters "$REF/adapter" "$S14" "$S15" --output-dir "$RUNS/hv_soup_seeds" --device "$DEV_B"
) &
wait

stamp "embedding ensembles (CPU)"
python "$HD/ensemble.py" --sources "$REF" "$RUNS/hv_ref_seed14" "$RUNS/hv_ref_seed15" --dest "$RUNS/hv_ens_seeds"
python "$HD/ensemble.py" --sources "$REF" "$RUNS/hv_more_data_4x" --dest "$RUNS/hv_ens_ref_4x"

bash "$HD/score_all.sh"
stamp "headroom done"
