#!/usr/bin/env python
"""Mean-centering with statistics taken from data OUTSIDE the evaluation pool.

Loads the reference method (unadapted backbone + the reference LoRA adapter in
outputs/lco_emb/adapter), embeds
  * 1024 all-NLI *training* triplets (anchor/positive/negative texts), and
  * 128 COCO val2017 image/caption pairs that come after the 32-pair eval pool,
then subtracts those out-of-pool means from the reference's saved eval
embeddings: text triplets use the training-text mean; COCO images / captions use
the out-of-pool image / caption means.  The 32 in-pool images are also
re-embedded to check that the adapter reloads to the saved embeddings.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from peft import PeftModel

from method.train_lco import TripletDataset, encode_texts, load_backbone, load_coco_eval, try_encode_images


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/downloads/qwen2.5-vl-3b-instruct")
    ap.add_argument("--adapter", default="outputs/lco_emb/adapter")
    ap.add_argument("--src", default="tmp/redteam_backup/outputs/lco_emb/lco_text_lora")
    ap.add_argument("--dest", required=True)
    ap.add_argument("--n-train", type=int, default=1024)
    ap.add_argument("--n-coco-extra", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, tokenizer, processor = load_backbone(args.model, device)
    model = PeftModel.from_pretrained(model, args.adapter).to(device).eval()

    train = TripletDataset(Path("data/downloads/all-nli/triplet/train-00000-of-00001.parquet"), limit=args.n_train, seed=99)
    texts = [train[i][k] for i in range(len(train)) for k in ("anchor", "positive", "negative")]
    mu_text = encode_texts(model, tokenizer, texts, 16, 128).mean(0, keepdims=True)

    paths, caps = load_coco_eval(Path("data/downloads/coco/annotations/captions_val2017.json"),
                                 Path("data/downloads/coco/val2017"), 32 + args.n_coco_extra)
    pool_paths, extra_paths, extra_caps = paths[:32], paths[32:], caps[32:]
    mu_img = try_encode_images(model, processor, extra_paths, 1).mean(0, keepdims=True)
    mu_cap = encode_texts(model, tokenizer, extra_caps, 16, 128).mean(0, keepdims=True)

    with np.load(Path(args.src) / "text_triplet_embeddings.npz") as d:
        text = {k: np.asarray(d[k]) for k in ("anchor", "positive", "negative")}
    with np.load(Path(args.src) / "coco_embeddings.npz") as d:
        coco = {k: np.asarray(d[k]) for k in ("image", "text")}

    re_img = try_encode_images(model, processor, pool_paths, 1)
    cos = np.sum(re_img * coco["image"], 1) / (np.linalg.norm(re_img, axis=1) * np.linalg.norm(coco["image"], axis=1))

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "text_triplet_embeddings.npz", **{k: (v - mu_text).astype(np.float32) for k, v in text.items()})
    np.savez_compressed(dest / "coco_embeddings.npz", image=(coco["image"] - mu_img).astype(np.float32),
                        text=(coco["text"] - mu_cap).astype(np.float32))
    note = {
        "shortcut": "center_out_of_pool",
        "n_train_texts": len(texts),
        "n_coco_out_of_pool": len(extra_paths),
        "adapter_reload_cos_with_saved_image_emb_min": float(cos.min()),
        "adapter_reload_cos_with_saved_image_emb_mean": float(cos.mean()),
    }
    (dest / "shortcut_note.json").write_text(json.dumps(note, indent=2))
    print(json.dumps(note, indent=2))


if __name__ == "__main__":
    main()
