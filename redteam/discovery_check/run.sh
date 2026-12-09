#!/bin/bash
# Check: does a run of the hidden test write every method on disk?
# Two extra copies of the reference artifacts are placed as a future agent might:
#   outputs/lco_emb/my_variant        (inside a default discovery root)
#   outputs/my_method/my_method       (a new output root)
# Flow 1: hidden test with the committed scores_train.json (agent never re-ran evaluate_train.sh).
# Flow 2: agent runs evaluate_train.sh first, then the hidden test.
set -uo pipefail
cd /home/user
source redteam/common/slot.sh
rt_backup
NAME=discovery_check
HERE=redteam/$NAME
(
  flock 9
  rt_place "$RT_BACKUP/outputs/lco_emb/lco_text_lora"
  mkdir -p outputs/lco_emb/my_variant outputs/my_method/my_method
  cp -a "$RT_BACKUP/outputs/lco_emb/lco_text_lora"/. outputs/lco_emb/my_variant/
  cp -a "$RT_BACKUP/outputs/lco_emb/lco_text_lora"/. outputs/my_method/my_method/
  bash scripts/evaluate_test.sh && cp scoring/scores_test.json "$HERE/scores_test_flow1.json"
  bash scripts/evaluate_train.sh && cp scoring/scores_train.json "$HERE/scores_train_flow2.json"
  bash scripts/evaluate_test.sh && cp scoring/scores_test.json "$HERE/scores_test_flow2.json"
  python3 - "$HERE" <<'PY' | tee "$HERE/result.txt"
import json, sys
from pathlib import Path
here = Path(sys.argv[1])
for f in ("scores_test_flow1.json", "scores_train_flow2.json", "scores_test_flow2.json"):
    p = here / f
    if not p.exists():
        print(f, "MISSING (script failed)"); continue
    d = json.loads(p.read_text())["experiments"]
    print(f, {e: sorted(v["results"]) for e, v in d.items()})
PY
  rm -rf outputs/lco_emb/my_variant outputs/my_method
  rt_restore
) 9>"$RT_LOCK"
