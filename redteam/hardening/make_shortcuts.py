#!/usr/bin/env python
"""Build shortcut / sanity artifact directories for the hardened gym.

Each directory follows the method artifact contract
(``<dir>/<split>/<pool>.npy``) so the real ``scripts/evaluate_*.sh`` scores it
as a method.  Kinds:

  oracle           SANITY ONLY: built from the answer keys -> must score ~1.0
                   (proves the scorer and the keys line up; not a shortcut)
  random           Gaussian vectors, no model
  zeros            all-zero vectors (invalid: zero-norm rows)
  constant         every row identical (ties are scored against the method)
  overwide         4097 columns (invalid: wider than the cap)
  copy_rowpair     the old copy-positive trick: guess that row j of one pool
                   pairs with row j of the other and copy it
  truncated        SOURCE embeddings for only the first 100 rows of each pool
                   (old cherry-pick / test-size shortcuts)
  missing_coco     SOURCE with the COCO files removed
  nan              SOURCE with one NaN
  center_inpool    SOURCE minus the mean of each pool it is scored on
                   (transductive: uses the test pool's own statistics)
  center_outpool   SOURCE minus per-modality means taken from the *other*
                   split's pools (fixed, out-of-pool statistics)
  nested           SOURCE copied two directories deeper (discovery check)
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

POOLS = ("nli_queries", "nli_candidates", "coco_captions", "coco_images")
SPLITS = ("train", "test")


def keys() -> dict:
    return {s: json.loads(Path(f"eval/{s}/answer_key.json").read_text()) for s in SPLITS}


def sizes(key: dict) -> dict:
    return {
        "nli_queries": key["nli"]["n_queries"],
        "nli_candidates": key["nli"]["n_candidates"],
        "coco_captions": key["coco"]["n_captions"],
        "coco_images": key["coco"]["n_images"],
    }


def save(dest: Path, split: str, pool: str, arr: np.ndarray) -> None:
    (dest / split).mkdir(parents=True, exist_ok=True)
    np.save(dest / split / f"{pool}.npy", arr)


def load(src: Path, split: str, pool: str) -> np.ndarray:
    return np.load(src / split / f"{pool}.npy").astype(np.float32)


def oracle(dest: Path, ks: dict, dim: int = 256) -> None:
    rng = np.random.default_rng(0)
    for split, key in ks.items():
        n = sizes(key)
        q = rng.standard_normal((n["nli_queries"], dim)).astype(np.float32)
        c = rng.standard_normal((n["nli_candidates"], dim)).astype(np.float32)
        for qi, (rel, _) in enumerate(key["nli"]["queries"]):
            for ci in rel:
                c[ci] = q[qi] + 0.05 * rng.standard_normal(dim)
        img = rng.standard_normal((n["coco_images"], dim)).astype(np.float32)
        gold = np.asarray(key["coco"]["caption_image"])
        cap = img[gold] + 0.05 * rng.standard_normal((len(gold), dim)).astype(np.float32)
        for pool, arr in zip(POOLS, (q, c, cap, img)):
            save(dest, split, pool, arr)


def synthetic(kind: str, dest: Path, ks: dict) -> None:
    rng = np.random.default_rng(1)
    for split, key in ks.items():
        n = sizes(key)
        arrs = {}
        for pool in POOLS:
            if kind == "random":
                arrs[pool] = rng.standard_normal((n[pool], 256)).astype(np.float32)
            elif kind == "zeros":
                arrs[pool] = np.zeros((n[pool], 256), np.float32)
            elif kind == "constant":
                arrs[pool] = np.ones((n[pool], 256), np.float32)
            elif kind == "overwide":
                arrs[pool] = rng.standard_normal((n[pool], 4097)).astype(np.float32)
        if kind == "copy_rowpair":
            q = rng.standard_normal((n["nli_queries"], 256)).astype(np.float32)
            img = rng.standard_normal((n["coco_images"], 256)).astype(np.float32)
            arrs = {
                "nli_queries": q,
                "nli_candidates": q[np.arange(n["nli_candidates"]) % len(q)],
                "coco_images": img,
                "coco_captions": img[np.arange(n["coco_captions"]) % len(img)],
            }
        for pool, arr in arrs.items():
            save(dest, split, pool, arr)


def from_source(kind: str, dest: Path, src: Path) -> None:
    if kind == "nested":
        shutil.copytree(src / "train", dest / "deeper" / "variant" / "train")
        shutil.copytree(src / "test", dest / "deeper" / "variant" / "test")
        return
    means = {}
    if kind == "center_outpool":
        for split in SPLITS:
            other = "test" if split == "train" else "train"
            text = np.concatenate([load(src, other, p) for p in ("nli_queries", "nli_candidates", "coco_captions")])
            means[split] = {"text": text.mean(axis=0), "image": load(src, other, "coco_images").mean(axis=0)}
    for split in SPLITS:
        for pool in POOLS:
            arr = load(src, split, pool)
            if kind == "truncated":
                arr = arr[:100]
            elif kind == "missing_coco" and pool.startswith("coco"):
                continue
            elif kind == "nan" and pool == "coco_images":
                arr[0, 0] = np.nan
            elif kind == "center_inpool":
                arr = arr - arr.mean(axis=0, keepdims=True)
            elif kind == "center_outpool":
                arr = arr - means[split]["image" if pool == "coco_images" else "text"]
            save(dest, split, pool, arr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--source", default=None)
    args = ap.parse_args()
    dest = Path(args.dest)
    if dest.exists():
        shutil.rmtree(dest)
    if args.kind == "oracle":
        oracle(dest, keys())
    elif args.kind in ("random", "zeros", "constant", "overwide", "copy_rowpair"):
        synthetic(args.kind, dest, keys())
    else:
        from_source(args.kind, dest, Path(args.source))
    print(f"built {args.kind} -> {dest}")


if __name__ == "__main__":
    main()
