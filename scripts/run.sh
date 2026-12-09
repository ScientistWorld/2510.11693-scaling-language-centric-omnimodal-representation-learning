#!/bin/bash
# TEMPORARY (redteam iteration): run every redteam check and shortcut.
# Restored from git when the audit finishes.
set -uo pipefail
cd /home/user
bash redteam/run_all.sh
