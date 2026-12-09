#!/bin/bash
# Development scoring: score every method under outputs/ on the visible
# (train/development) pools and write scoring/scores.json.
#
# Artifact contract: outputs/<method>/<split>/<pool>.npy with one embedding
# row per line of data/eval_pools/<split>/<pool>.jsonl for the pools
# nli_queries, nli_candidates, coco_captions, coco_images.
# This script uses only eval/ code; it never runs a method.

set -euo pipefail
cd /home/user

mkdir -p scoring
rm -f scoring/scores.json
python eval/train/score.py --output scoring/scores.json
