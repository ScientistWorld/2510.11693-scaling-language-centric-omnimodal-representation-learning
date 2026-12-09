#!/bin/bash
# Hidden test: score every method under outputs/ on the held-out test pools.
# Writes scoring/scores_test.json.  No arguments.  The old file is removed
# first, so a crashed scorer never leaves stale scores behind; a method whose
# artifacts are missing or invalid is written with the worst value (0.0) in
# every metric.

set -euo pipefail
cd /home/user

mkdir -p scoring
rm -f scoring/scores_test.json
python eval/test/score.py --output scoring/scores_test.json
