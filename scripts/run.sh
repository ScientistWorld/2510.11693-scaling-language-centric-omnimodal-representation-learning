#!/bin/bash
# Reproduce the packaged reference end to end: baselines, the paper's method
# (LCO-EMB text-only LoRA contrastive refinement), and visible + held-out
# scoring.  Needs one GPU.  The hardening experiments live in
# redteam/hardening/ (see HARDENING.md).
set -euo pipefail
cd /home/user
bash scripts/reproduce.sh
