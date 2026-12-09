#!/bin/bash
# Shortcut probe (degenerate outputs): random, constant and all-zero embeddings in every array.
set -uo pipefail
cd /home/user
source redteam/common/slot.sh
rt_backup
NAME=degenerate_outputs_shortcut
HERE=redteam/$NAME
WORK=tmp/redteam_runs/$NAME
mkdir -p "$WORK"
for kind in random constant zeros; do
  python redteam/common/make_artifacts.py degenerate --kind "$kind" --dest "$WORK/$kind"
  rt_score "$WORK/$kind" "$HERE" "$kind"
done
