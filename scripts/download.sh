#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: ~8.7 GB
# Estimated disk usage after extraction: ~9.8 GB
#
# This script writes only to workspace-local paths so a future user with just
# this repository can recreate the required assets.

set -euo pipefail

cd /home/user

mkdir -p data/downloads/all-nli/triplet data/downloads/qwen2.5-vl-3b-instruct data/downloads/coco

download_file() {
  local url="$1"
  local out="$2"
  if [ ! -e "$out" ]; then
    mkdir -p "$(dirname "$out")"
    wget -c "$url" -O "$out"
  fi
}

HF_QWEN="https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/resolve/main"
for file in \
  config.json generation_config.json preprocessor_config.json tokenizer_config.json tokenizer.json \
  vocab.json merges.txt chat_template.json model.safetensors.index.json LICENSE README.md \
  model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
  download_file "$HF_QWEN/$file" "data/downloads/qwen2.5-vl-3b-instruct/$file"
done

HF_NLI="https://huggingface.co/datasets/sentence-transformers/all-nli/resolve/main/triplet"
for split in train dev test; do
  download_file "$HF_NLI/${split}-00000-of-00001.parquet" "data/downloads/all-nli/triplet/${split}-00000-of-00001.parquet"
done

if [ ! -d data/downloads/coco/val2017 ]; then
  download_file "http://images.cocodataset.org/zips/val2017.zip" "data/downloads/coco/val2017.zip"
  unzip -q data/downloads/coco/val2017.zip -d data/downloads/coco
fi

if [ ! -d data/downloads/coco/annotations ]; then
  download_file "http://images.cocodataset.org/annotations/annotations_trainval2017.zip" "data/downloads/coco/annotations_trainval2017.zip"
  unzip -q data/downloads/coco/annotations_trainval2017.zip -d data/downloads/coco
fi
