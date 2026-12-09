#!/bin/bash
# Hardening job 3 (headroom check, resumed after a worker loss): see
# redteam/hardening/run_headroom.sh.  Finished steps are skipped; every step
# has a timeout so a hang cannot hold the GPUs.
# After this job, run.sh is restored to the end-to-end reference reproduction.
set -uo pipefail
cd /home/user
STEP_TIMEOUT=2700 bash redteam/hardening/run_headroom.sh
