#!/bin/bash
# Reproduce the packaged reference end to end (needs one GPU):
#   1. unadapted-backbone and projection-only baselines
#   2. the paper's method (LCO-EMB text-only LoRA contrastive refinement)
#   3. visible and held-out scoring of every method under outputs/
#
# Assumes scripts/download.sh has been run and the container is built.

set -euo pipefail
cd /home/user

bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
