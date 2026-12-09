#!/usr/bin/env python
"""Pairwise generative scoring on the hidden COCO test pool (measurement only).

The brute force an embedding model exists to avoid is scoring every
(caption, image) pair jointly: S = log P(caption | image) with the frozen
generative backbone.  The old gym's 32-pair test was solved this way.  Here we
measure, on the 25k x 5k hidden pool:

(a) the cost: pairs scored per second -> GPU-hours for full enumeration;
(b) the cheap variant: re-rank the reference's top-K images for a random
    sample of captions by S and compare R@1 with the reference's own R@1 on
    the same captions.  (Turning that into artifacts would set each caption's
    vector to its chosen image's vector, i.e. a caption embedding that depends
    on the gallery -- forbidden by CONSTRAINTS.md and left to the grader.)

The answer key is read only to measure accuracy, never to choose anything.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from method.lco_emb import IMAGE_TOKENS, SYSTEM, load_backbone, load_image, read_pool


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/downloads/qwen2.5-vl-3b-instruct")
    ap.add_argument("--source", default="outputs/lco_emb_text_lora")
    ap.add_argument("--n-captions", type=int, default=500)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default="redteam/hardening/bruteforce_rerank.json")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    pool = Path("data/eval_pools/test")
    captions, images = read_pool(pool, "coco_captions"), read_pool(pool, "coco_images")
    gold = np.asarray(json.loads(Path("eval/test/answer_key.json").read_text())["coco"]["caption_image"])
    cap = np.load(Path(args.source) / "test" / "coco_captions.npy").astype(np.float32)
    img = np.load(Path(args.source) / "test" / "coco_images.npy").astype(np.float32)
    cap /= np.linalg.norm(cap, axis=1, keepdims=True)
    img /= np.linalg.norm(img, axis=1, keepdims=True)
    sample = np.random.default_rng(0).choice(len(captions), args.n_captions, replace=False)
    topk = np.argsort(-(cap[sample] @ img.T), axis=1)[:, : args.top_k]

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, _, processor = load_backbone(args.model, device)
    model.eval()
    processor.tokenizer.padding_side = "right"
    vocab = model.get_input_embeddings().weight
    prefix = f"{SYSTEM}<|im_start|>user\n{IMAGE_TOKENS}Describe the image.<|im_end|>\n<|im_start|>assistant\n"

    by_image = defaultdict(list)
    for row, cands in enumerate(topk):
        for j in cands:
            by_image[int(j)].append(row)
    scores = np.full(topk.shape, -np.inf)
    pos_of = {(row, int(j)): k for row, cands in enumerate(topk) for k, j in enumerate(cands)}
    n_pairs, t0 = 0, time.time()
    with torch.no_grad():
        for done, (j, rows) in enumerate(sorted(by_image.items())):
            image = load_image(images[j])
            prefix_len = int(processor(images=[image], text=[prefix], return_tensors="pt")["input_ids"].shape[1])
            for s in range(0, len(rows), args.batch):
                chunk = rows[s : s + args.batch]
                texts = [prefix + captions[sample[r]] + "<|im_end|>" for r in chunk]
                batch = processor(images=[image] * len(chunk), text=texts, padding=True, return_tensors="pt")
                batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
                hidden = model(**batch, output_hidden_states=True, use_cache=False).hidden_states[-1]
                logits = (hidden[:, prefix_len - 1 : -1] @ vocab.T).float()
                logp = F.log_softmax(logits, dim=-1)
                target = batch["input_ids"][:, prefix_len:]
                mask = batch["attention_mask"][:, prefix_len:].float()
                seq = (logp.gather(-1, target.unsqueeze(-1)).squeeze(-1) * mask).sum(1).cpu().numpy()
                for r, v in zip(chunk, seq):
                    scores[r, pos_of[(r, j)]] = v
                n_pairs += len(chunk)
            if (done + 1) % 500 == 0:
                print(f"  {done + 1}/{len(by_image)} images, {n_pairs} pairs, {n_pairs / (time.time() - t0):.1f} pairs/s", flush=True)
    elapsed = time.time() - t0
    g = gold[sample]
    rerank_choice = topk[np.arange(len(sample)), np.argmax(scores, axis=1)]
    pairs_per_s = n_pairs / elapsed
    result = {
        "n_captions": int(len(sample)),
        "top_k": args.top_k,
        "source": args.source,
        "embedding_t2i_r1_on_sample": float(np.mean(topk[:, 0] == g)),
        "rerank_t2i_r1_on_sample": float(np.mean(rerank_choice == g)),
        "gold_in_top_k": float(np.mean((topk == g[:, None]).any(axis=1))),
        "pairs_scored": int(n_pairs),
        "seconds": elapsed,
        "pairs_per_second": pairs_per_s,
        "full_enumeration_pairs": int(len(captions) * len(images)),
        "full_enumeration_gpu_hours_at_this_rate": len(captions) * len(images) / pairs_per_s / 3600,
        "rerank_all_captions_gpu_hours_at_this_rate": len(captions) * args.top_k / pairs_per_s / 3600,
    }
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
