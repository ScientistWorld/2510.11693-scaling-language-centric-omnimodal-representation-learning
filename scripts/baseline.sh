#!/bin/bash
# Baselines from the paper's Table 3 on the same backbone and prompts:
#   qwen2_5_vl_base         unadapted backbone (no training)
#   linear_projection_text  frozen backbone + linear projection trained on the
#                           same all-NLI triplets with the same recipe
#
# Usage: bash scripts/baseline.sh   (DEVICE, LIMIT_TRAIN optional)

set -euo pipefail
cd /home/user

DEVICE="${DEVICE:-cuda}"
python baseline/base_embeddings.py --output-dir outputs/qwen2_5_vl_base --device "$DEVICE"
python baseline/projection_adapter.py --limit-train "${LIMIT_TRAIN:-30720}" --base-dir outputs/qwen2_5_vl_base \
  --output-dir outputs/linear_projection_text --device "$DEVICE"
