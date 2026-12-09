#!/usr/bin/env python
"""Embedding ensemble: average of L2-normalised embeddings from several trained
encoders.  Every item's vector is still a function of that item alone."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

POOLS = ("nli_queries", "nli_candidates", "coco_captions", "coco_images")

ap = argparse.ArgumentParser()
ap.add_argument("--sources", nargs="+", required=True)
ap.add_argument("--dest", required=True)
args = ap.parse_args()
for split in ("train", "test"):
    for pool in POOLS:
        acc = None
        for src in args.sources:
            x = np.load(Path(src) / split / f"{pool}.npy").astype(np.float32)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            acc = x if acc is None else acc + x
        out = Path(args.dest) / split
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / f"{pool}.npy", (acc / len(args.sources)).astype(np.float16))
print(f"ensemble of {len(args.sources)} -> {args.dest}")
