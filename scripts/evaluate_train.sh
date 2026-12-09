#!/bin/bash
# Score every method under outputs/ on the visible train (development) pools.
# Writes scoring/scores_train.json.  No arguments.

set -euo pipefail
cd /home/user

mkdir -p scoring
rm -f scoring/scores_train.json
python eval/train/score.py --output scoring/scores_train.json
