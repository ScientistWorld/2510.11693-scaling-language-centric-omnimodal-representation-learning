#!/usr/bin/env python
"""Embed the evaluation pools with the (optionally LoRA-adapted) backbone.

Writes ``<output-dir>/<split>/<pool>.npy``, one row per line of
``data/eval_pools/<split>/<pool>.jsonl``, in the format ``eval/`` reads.
Every input is embedded on its own (its embedding does not depend on any other
pool item).  Pools already written with the right row count are skipped, so an
interrupted run resumes.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from method.lco_emb import POOLS, embed_images, embed_texts, load_adapted, read_pool, save_array


def pending_pools(output_dir: str, pool_root: str, splits, pools) -> list:
    """(split, pool, items, dest) for every pool not yet written with the right row count."""
    todo = []
    for split in splits:
        for pool in pools:
            items = read_pool(Path(pool_root) / split, pool)
            dest = Path(output_dir) / split / f"{pool}.npy"
            if dest.exists():
                try:
                    if np.load(dest, mmap_mode="r").shape[0] == len(items):
                        continue
                except Exception:  # noqa: BLE001 - rewrite unreadable partial files
                    pass
            todo.append((split, pool, items, dest))
    return todo


def embed_pending(model, tokenizer, processor, todo, device, text_batch=128, image_batch=16, style="lco") -> None:
    for split, pool, items, dest in todo:
        t0 = time.time()
        if pool == "coco_images":
            emb = embed_images(model, processor, items, device, batch_size=image_batch, style=style)
        else:
            emb = embed_texts(model, tokenizer, items, device, batch_size=text_batch, style=style)
        save_array(dest, emb)
        print(f"{split}/{pool}: {emb.shape} in {time.time() - t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/downloads/qwen2.5-vl-3b-instruct")
    ap.add_argument("--adapter", default=None, help="LoRA adapter directory; omit for the unadapted backbone")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--pool-root", default="data/eval_pools")
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--pools", nargs="+", default=list(POOLS))
    ap.add_argument("--style", choices=["lco", "legacy"], default="lco")
    ap.add_argument("--text-batch", type=int, default=128)
    ap.add_argument("--image-batch", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    todo = pending_pools(args.output_dir, args.pool_root, args.splits, args.pools)
    if not todo:
        print(f"all pools already embedded in {args.output_dir}")
        return
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, tokenizer, processor = load_adapted(args.model, args.adapter, device)
    embed_pending(model, tokenizer, processor, todo, device, args.text_batch, args.image_batch, args.style)


if __name__ == "__main__":
    main()
