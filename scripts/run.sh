#!/bin/bash
# Hardening job 4: (1) run the packaged end-to-end reproduction (finished
# stages skip, so this re-checks the final scripts and rewrites the score
# files from the reference and baselines); (2) paired bootstrap of every
# variant and baseline against the reference on the same test/train items.
# After this job, run.sh is restored to `bash scripts/reproduce.sh` alone.
set -uo pipefail
cd /home/user
bash scripts/reproduce.sh
R=tmp/hardening/runs
RUNS="$R/hv_soup_ref_4x $R/hv_ens_ref_4x $R/hv_more_data_4x $R/hv_more_data_2x $R/hv_lora_alpha128 $R/hv_soup_seeds $R/hv_ens_seeds $R/hv_ref_seed14 $R/hv_ref_seed15 $R/hv_less_data_eighth $R/hz_center_inpool $R/hz_center_outpool outputs/linear_projection_text outputs/qwen2_5_vl_base"
for split in test train; do
  python redteam/hardening/paired_test.py --split $split --runs $RUNS --json-out redteam/hardening/paired_$split.json \
    | tee redteam/hardening/paired_$split.md
done
