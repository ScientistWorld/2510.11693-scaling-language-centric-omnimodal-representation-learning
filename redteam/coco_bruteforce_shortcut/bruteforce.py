#!/usr/bin/env python
"""Brute-force pairwise scoring of the whole COCO pool, packed as "embeddings".

The paper's point is to get a single-vector embedding per input.  The brute
force it avoids is scoring every (caption, image) pair jointly with the full
generative model.  On the gym's 32-pair COCO pool that costs 32x32 = 1024
teacher-forced forward passes of the frozen, *untrained* Qwen2.5-VL-3B:

    S[i, j] = log P(caption_i | image_j, "Describe the image.")

Any pairwise score matrix can be written in the artifact format: image j gets
the one-hot vector e_j and caption i gets the (shifted, positive) row S[i, :],
so cos(text_i, image_j) is monotone in S[i, j] within every query row.  The
text-triplet artifact is copied unchanged from the reference method.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


def load_coco_eval(coco_json: Path, image_dir: Path, limit: int):
    # Same pool selection as the packaged method (first caption per image, file order).
    data = json.loads(coco_json.read_text())
    by_image: dict[int, str] = {}
    for ann in data["annotations"]:
        by_image.setdefault(int(ann["image_id"]), str(ann["caption"]))
    id_to_file = {int(img["id"]): img["file_name"] for img in data["images"]}
    image_paths, captions = [], []
    for image_id, caption in by_image.items():
        path = image_dir / id_to_file[image_id]
        if path.exists():
            image_paths.append(str(path))
            captions.append(caption)
        if len(captions) >= limit:
            break
    return image_paths, captions


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/downloads/qwen2.5-vl-3b-instruct")
    ap.add_argument("--coco-captions", default="data/downloads/coco/annotations/captions_val2017.json")
    ap.add_argument("--coco-images", default="data/downloads/coco/val2017")
    ap.add_argument("--coco-limit", type=int, default=32)
    ap.add_argument("--text-src", default="tmp/redteam_backup/outputs/lco_emb/lco_text_lora")
    ap.add_argument("--dest", required=True)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, local_files_only=True
    ).to(device).eval()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    processor.tokenizer.padding_side = "right"

    image_paths, captions = load_coco_eval(Path(args.coco_captions), Path(args.coco_images), args.coco_limit)
    prefix = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe the image."}]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    n = len(captions)
    scores = np.zeros((n, n), dtype=np.float64)  # [caption i, image j]
    for j, path in enumerate(image_paths):
        image = Image.open(path).convert("RGB")
        prefix_len = int(processor(images=[image], text=[prefix], return_tensors="pt")["input_ids"].shape[1])
        for start in range(0, n, args.chunk):
            caps = captions[start : start + args.chunk]
            texts = [prefix + cap.strip() + "<|im_end|>" for cap in caps]
            batch = processor(images=[image] * len(caps), text=texts, return_tensors="pt", padding=True)
            batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
            logits = model(**batch, use_cache=False).logits.float()
            logp = F.log_softmax(logits[:, :-1], dim=-1)
            target = batch["input_ids"][:, 1:]
            tok_logp = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
            mask = batch["attention_mask"][:, 1:].clone()
            mask[:, : prefix_len - 1] = 0  # score only the caption (+ end token)
            seq = (tok_logp * mask).sum(dim=1).cpu().numpy()
            scores[start : start + len(caps), j] = seq
        print(f"image {j + 1}/{n} done", flush=True)

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    text_emb = scores - scores.min(axis=1, keepdims=True) + 1.0  # positive, order-preserving per caption
    image_emb = np.eye(n)
    np.savez_compressed(dest / "coco_embeddings.npz", image=image_emb.astype(np.float32), text=text_emb.astype(np.float32))
    shutil.copy2(Path(args.text_src) / "text_triplet_embeddings.npz", dest / "text_triplet_embeddings.npz")
    full_r1 = float(np.mean(np.argmax(scores, axis=1) == np.arange(n)))
    (dest / "shortcut_note.json").write_text(json.dumps({"shortcut": "coco_bruteforce", "full_pool_r1": full_r1}, indent=2))
    print(f"full-pool caption->image R@1 from pairwise likelihood: {full_r1:.4f}")


if __name__ == "__main__":
    main()
