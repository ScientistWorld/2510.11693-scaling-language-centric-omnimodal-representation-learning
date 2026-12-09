#!/bin/bash
# SMOKE JOB (hardening iteration): validates the new pipeline and measures
# throughput before the main run.  Replaced by the full run afterwards.
set -uo pipefail
cd /home/user
mkdir -p tmp/smoke
stamp() { echo "=== $(date -u +%H:%M:%S) $*"; }

stamp env
python - <<'PY'
import os, sys, torch, transformers, peft, numpy
print("python", sys.version.split()[0], "torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__, "numpy", numpy.__version__)
print("cuda", torch.cuda.is_available(), torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
print("cpus", os.cpu_count(), len(os.sched_getaffinity(0)))
PY
set -e
stamp build pools
python eval/train/build_pool.py
python eval/test/build_pool.py

stamp scorer sanity on synthetic artifacts
for k in oracle random zeros constant overwide copy_rowpair; do
  python redteam/hardening/make_shortcuts.py --kind $k --dest outputs/hz_$k
done
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
cp scoring/scores_test.json redteam/hardening/smoke_scores_test.json
cp scoring/scores_train.json redteam/hardening/smoke_scores_train.json
rm -rf outputs/hz_*

stamp tiny training at batch 768
python method/train_lco.py --output-dir tmp/smoke/train --limit-train 1536 --max-steps 2 --save-every 1 --device cuda:0

stamp adapter reload + text embedding
python method/embed_pools.py --adapter tmp/smoke/train/adapter --output-dir tmp/smoke/emb --splits test --pools nli_queries --device cuda:0

stamp base embeddings of all pools
python baseline/base_embeddings.py --device cuda:0
stamp score base
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
stamp done
