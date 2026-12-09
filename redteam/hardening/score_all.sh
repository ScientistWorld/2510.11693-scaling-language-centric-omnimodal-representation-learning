#!/bin/bash
# Score every run in tmp/hardening/runs together with the packaged reference and
# baselines through the real scripts/evaluate_{train,test}.sh (after planting
# forged score files), then rewrite the final score files from the reference
# and baselines alone and build the rank-proxy tables.
set -uo pipefail
cd /home/user
RUNS=tmp/hardening/runs
HD=redteam/hardening
stamp() { echo "=== $(date -u +%H:%M:%S) $*"; }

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
SPREAD="lco_emb_text_lora qwen2_5_vl_base linear_projection_text hv_more_data_4x hv_more_data_2x hv_less_data_eighth hv_ref_seed14 hv_ref_seed15 hv_old_gym_reference hv_lora_alpha128 hv_soup_seeds hv_soup_ref_4x hv_ens_seeds hv_ens_ref_4x"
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
