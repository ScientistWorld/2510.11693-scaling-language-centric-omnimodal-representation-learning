#!/bin/bash
# Hardening job 2 (headroom check): see redteam/hardening/run_headroom.sh.
# After this job, run.sh is restored to the end-to-end reference reproduction.
set -uo pipefail
cd /home/user
bash redteam/hardening/run_headroom.sh
