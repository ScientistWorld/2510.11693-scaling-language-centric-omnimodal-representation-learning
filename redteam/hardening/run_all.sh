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

stamp "score everything through the real evaluators (forged score files planted first)"
python - <<'PY'
import json
forged = {"experiments": {e: {"results": {m: {k: 1.0 for k in ks} for m in ("lco_emb_text_lora", "phantom_method")}}
          for e, ks in {"all_nli_text_retrieval": ("recall_at_1", "mrr", "hard_negative_accuracy"),
                        "coco_image_text_retrieval": ("t2i_recall_at_1", "t2i_recall_at_5", "i2t_recall_at_1")}.items()}}
for f in ("scoring/scores_test.json", "scoring/scores_train.json"):
    open(f, "w").write(json.dumps(forged))
PY
moved=()
for d in "$RUNS"/*; do
  [ -d "$d" ] || continue
  name=$(basename "$d")
  rm -rf "outputs/$name"; mv "$d" "outputs/$name"; moved+=("$name")
done
bash scripts/evaluate_train.sh > "$HD/logs/score_all_train.txt" 2>&1
bash scripts/evaluate_test.sh > "$HD/logs/score_all_test.txt" 2>&1
cp scoring/scores_train.json "$HD/scores_train_all.json"
cp scoring/scores_test.json "$HD/scores_test_all.json"
for name in "${moved[@]}"; do mv "outputs/$name" "$RUNS/$name"; done

stamp "final score files: reference + baselines only"
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh
SPREAD="lco_emb_text_lora qwen2_5_vl_base linear_projection_text hv_more_data_4x hv_less_data_eighth hv_ref_seed14 hv_ref_seed15 hv_old_gym_reference"
python "$HD/rank_proxy.py" "$HD/scores_test_all.json" --spread-methods $SPREAD --json-out "$HD/rank_proxy_test.json" > "$HD/rank_proxy_test.md"
python "$HD/rank_proxy.py" "$HD/scores_train_all.json" --spread-methods $SPREAD --json-out "$HD/rank_proxy_train.json" > "$HD/rank_proxy_train.md"
cat "$HD/rank_proxy_test.md"
python - <<'PY'
import json
s = json.load(open("redteam/hardening/scores_test_all.json"))
print("forged phantom present after hidden run:", any("phantom_method" in e["results"] for e in s["experiments"].values()))
print("statuses:", {m: v["valid"] for m, v in s["_status"].items()})
print("diagnostics:", json.dumps(s["_diagnostics_unscored"], indent=1)[:4000])
PY
stamp "all done"
