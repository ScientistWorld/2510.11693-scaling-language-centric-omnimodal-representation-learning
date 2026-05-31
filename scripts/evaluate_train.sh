#!/bin/bash
# Score the visible train slice from saved method artifacts.

set -euo pipefail

cd /home/user

mkdir -p scoring

python eval/train/score_slice.py "$@" --output scoring/scores_train.json
