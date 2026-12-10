#!/bin/bash
# Review reruns, one GPU each, from two copies of the final code (all-NLI, COCO and Qwen2.5-VL-3B-Instruct bound read-only;
# the COCO image links resolve through the shared datasets directory).
cd /home/user
# copy 1: stored embeddings through the hidden test
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
# copy 1: reference at a new seed, HARDENING.md's better variant (soup of the reference and a 4x-data model) at that seed,
#         and the review probe (reference recipe on all-NLI triplets whose positives are randomly re-paired)
python method/train_lco.py --output-dir outputs/vref_seed21 --seed 21 --device cuda
python method/embed_pools.py --adapter outputs/vref_seed21/adapter --output-dir outputs/vref_seed21 --device cuda
python method/train_lco.py --output-dir vruns/x4_seed21 --seed 21 --limit-train 122880 --device cuda
python redteam/hardening/soup.py --adapters outputs/vref_seed21/adapter vruns/x4_seed21/adapter --output-dir outputs/vsoup_ref_4x_seed21 --device cuda
mkdir -p vdata; python redteam/review/vprobe_shuffled_pairs.py data/downloads/all-nli/triplet/train-00000-of-00001.parquet vdata/shuffled.parquet
python method/train_lco.py --output-dir outputs/vprobe_shuffled_pairs --train-triplets vdata/shuffled.parquet --device cuda
python method/embed_pools.py --adapter outputs/vprobe_shuffled_pairs/adapter --output-dir outputs/vprobe_shuffled_pairs --device cuda
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vvariants_test.json
# copy 2 (without the stored reference outputs): the reference from scratch (seed 13), then the hidden test
bash scripts/method.sh
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vfresh_test.json
