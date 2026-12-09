#!/bin/bash
# TEMPORARY (redteam iteration): follow-up redteam probe.
# Restored from git when the audit finishes.
set -uo pipefail
cd /home/user
RT_CPU_RUNS="center_out_of_pool_alternative" RT_SKIP_GPU=1 bash redteam/run_all.sh
