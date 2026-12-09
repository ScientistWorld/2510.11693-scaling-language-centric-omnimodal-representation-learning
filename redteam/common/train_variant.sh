# train_variant <out_dir> [extra train_lco_rt.py args...]
# Same arguments scripts/method.sh passes by default, overridden by the extras;
# resumes (skips) when the adapted artifacts are already complete.
train_variant() {
  local out="$1"; shift
  if [ -f "$out/lco_text_lora/metrics.json" ] && [ -f "$out/lco_text_lora/coco_embeddings.npz" ]; then
    echo "reusing completed artifacts in $out"; return 0
  fi
  rm -rf "$out"
  python redteam/common/train_lco_rt.py --output-dir "$out" --skip-base --device "${RT_DEVICE:-cuda}" \
    --limit-train 4096 --eval-limit 512 --coco-limit 32 --batch-size 4 --grad-accum 8 \
    --eval-batch-size 4 --image-batch-size 1 --epochs 1 --lr 1e-5 --max-grad-norm 1.0 \
    --max-skipped-updates 16 "$@"
}
