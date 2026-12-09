#!/bin/bash
# Hardening job: rebuild the reference and baselines from the final code, run
# better/weaker variants, seed replicates and shortcuts, and score everything
# through the real evaluators.  See redteam/hardening/run_all.sh.
# (A fresh end-to-end reproduction of the reference alone: scripts/reproduce.sh.)
set -uo pipefail
cd /home/user
bash redteam/hardening/run_all.sh
