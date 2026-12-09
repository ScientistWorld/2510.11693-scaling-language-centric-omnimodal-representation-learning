#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container or
# submitting compute jobs.  Idempotent: every fetch is skipped when its target
# already exists.  Writes only to data/downloads/.
#
# Estimated download: ~7.5 GB model + ~1 GB COCO val2017 + ~0.8 GB COCO
# train2017 slice + 40 MB all-NLI + 0.25 GB annotations archive (deleted after
# extracting the train captions).  Disk after extraction: ~10 GB.
#
# Not downloaded on purpose: the all-NLI *test* split and the COCO *val*
# captions.  The held-out test pools are built from them, and their pairing
# lives only in eval/test/.

set -euo pipefail

cd /home/user

DL=data/downloads
mkdir -p "$DL/all-nli/triplet" "$DL/qwen2.5-vl-3b-instruct" "$DL/coco/annotations" "$DL/coco/train2017_slice"

download_file() {
  local url="$1"
  local out="$2"
  if [ ! -s "$out" ]; then
    mkdir -p "$(dirname "$out")"
    wget -q -c "$url" -O "$out.part"
    mv "$out.part" "$out"
  fi
}

# Backbone: Qwen2.5-VL-3B-Instruct
HF_QWEN="https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/resolve/main"
for file in \
  config.json generation_config.json preprocessor_config.json tokenizer_config.json tokenizer.json \
  vocab.json merges.txt chat_template.json model.safetensors.index.json LICENSE README.md \
  model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
  download_file "$HF_QWEN/$file" "$DL/qwen2.5-vl-3b-instruct/$file"
done

# Training data (train split) and the visible development split (dev).
HF_NLI="https://huggingface.co/datasets/sentence-transformers/all-nli/resolve/main/triplet"
for split in train dev; do
  download_file "$HF_NLI/${split}-00000-of-00001.parquet" "$DL/all-nli/triplet/${split}-00000-of-00001.parquet"
done

# COCO val2017 images (inputs of the held-out test pools; captions not fetched).
if [ ! -d "$DL/coco/val2017" ] || [ "$(ls "$DL/coco/val2017" | wc -l)" -lt 5000 ]; then
  download_file "http://images.cocodataset.org/zips/val2017.zip" "$DL/coco/val2017.zip"
  unzip -q -o "$DL/coco/val2017.zip" -d "$DL/coco"
  rm -f "$DL/coco/val2017.zip"
fi

# COCO train2017: only the 5000 images of the visible development pool.
python3 - <<'PY' > "$DL/coco/train2017_slice_missing.txt"
import json, os
for line in open("data/eval_pools/train/coco_images.jsonl", encoding="utf-8"):
    path = json.loads(line)["image"]
    if not os.path.exists(path):
        print("http://images.cocodataset.org/train2017/" + os.path.basename(path))
PY
if [ -s "$DL/coco/train2017_slice_missing.txt" ]; then
  xargs -P 8 -n 32 wget -q -nc -P "$DL/coco/train2017_slice" < "$DL/coco/train2017_slice_missing.txt"
fi
rm -f "$DL/coco/train2017_slice_missing.txt"

# COCO train captions: only needed to rebuild the visible pools (eval/train/build_pool.py).
if [ ! -s "$DL/coco/annotations/captions_train2017.json" ]; then
  download_file "http://images.cocodataset.org/annotations/annotations_trainval2017.zip" "$DL/coco/annotations_trainval2017.zip"
  unzip -q -o -j "$DL/coco/annotations_trainval2017.zip" annotations/captions_train2017.json -d "$DL/coco/annotations"
  rm -f "$DL/coco/annotations_trainval2017.zip"
fi
