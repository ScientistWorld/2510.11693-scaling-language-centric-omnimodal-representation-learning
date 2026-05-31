#!/bin/bash
# Reproduce the packaged core experiment end-to-end.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction entry point. It regenerates method
# artifacts, optional ablation artifacts, and all standard scores from those
# artifacts.

set -euo pipefail

cd /home/user

bash scripts/method.sh

if [ "${RUN_PROJECTION_ABLATION:-1}" = "1" ]; then
  python baseline/projection_adapter.py
  bash scripts/evaluate.sh
fi

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
