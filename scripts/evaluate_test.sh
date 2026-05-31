#!/bin/bash
# Score the held-out test slice from the same methods scored on train.

set -euo pipefail

cd /home/user

mkdir -p scoring

TRAIN_SCORES="scoring/scores_train.json"
if [ -f "$TRAIN_SCORES" ]; then
  python eval/test/score_slice.py "$@" --require-methods-from "$TRAIN_SCORES" --output scoring/scores_test.json
else
  python eval/test/score_slice.py "$@" --output scoring/scores_test.json
fi
