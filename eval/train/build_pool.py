#!/usr/bin/env python
"""Build the visible TRAIN (development) evaluation pools and their answer key.

Outputs are committed and visible to every method developer:

* ``data/eval_pools/train/*.jsonl`` -- the inputs a method embeds; each pool
  is shuffled independently.
* ``eval/train/answer_key.json`` -- which rows match which.

Sources (public):

* all-NLI triplet *dev* split (``data/downloads/all-nli/triplet/dev-00000-of-00001.parquet``).
* 5000 COCO train2017 images sampled with a fixed seed, and their captions
  (``captions_train2017.json`` from
  http://images.cocodataset.org/annotations/annotations_trainval2017.zip).
  ``scripts/download.sh`` fetches exactly these images into
  ``data/downloads/coco/train2017_slice``.

The pools mirror the held-out test pools in size and construction so that a
method scores alike on both.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

SPLIT = "train"
SEED = 7101
N_COCO_IMAGES = 5000
CAPTIONS_PER_IMAGE = 5


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def read_triplets(path: Path) -> list[tuple[str, str, str]]:
    import pandas as pd  # only needed when (re)building

    frame = pd.read_parquet(path)
    cols = {c.lower(): c for c in frame.columns}
    a_col, p_col, n_col = cols["anchor"], cols["positive"], cols["negative"]
    rows = []
    for a, p, n in zip(frame[a_col], frame[p_col], frame[n_col]):
        a, p, n = clean(a), clean(p), clean(n)
        if a and p and n and len({a, p, n}) == 3:
            rows.append((a, p, n))
    return rows


def build_nli(rows: list[tuple[str, str, str]], rng: random.Random) -> tuple[list[str], list[str], dict]:
    anchors = sorted({a for a, _, _ in rows})
    candidates = sorted({p for _, p, _ in rows} | {n for _, _, n in rows})
    rng.shuffle(anchors)
    rng.shuffle(candidates)
    q_index = {t: i for i, t in enumerate(anchors)}
    c_index = {t: i for i, t in enumerate(candidates)}
    pos: dict[str, set[str]] = defaultdict(set)
    neg: dict[str, set[str]] = defaultdict(set)
    for a, p, n in rows:
        pos[a].add(p)
        neg[a].add(n)

    queries = []
    relevant_of: dict[str, set[str]] = {}
    for a in anchors:
        conflict = pos[a] & neg[a]
        masked = set(conflict)
        if a in c_index:
            masked.add(a)  # never let a query match its own text
        relevant = pos[a] - masked
        relevant_of[a] = relevant
        queries.append([sorted(c_index[t] for t in relevant), sorted(c_index[t] for t in masked)])

    triplets = set()
    for a, p, n in rows:
        if p in relevant_of[a] and n not in pos[a]:
            triplets.add((q_index[a], c_index[p], c_index[n]))

    key = {
        "n_queries": len(anchors),
        "n_candidates": len(candidates),
        "queries": queries,  # per query row: [relevant candidate rows, masked candidate rows]
        "triplets": sorted(triplets),  # (query row, positive candidate row, hard-negative candidate row)
    }
    return anchors, candidates, key


def build_coco(captions_json: Path, image_prefix: str, rng: random.Random, n_images: int | None) -> tuple[list[str], list[str], dict]:
    data = json.loads(captions_json.read_text())
    files = {int(img["id"]): img["file_name"] for img in data["images"]}
    by_image: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for ann in data["annotations"]:
        text = clean(ann["caption"])
        if text:
            by_image[int(ann["image_id"])].append((int(ann["id"]), text))
    eligible = sorted(i for i, caps in by_image.items() if len(caps) >= CAPTIONS_PER_IMAGE and i in files)
    chosen = eligible if n_images is None else sorted(rng.sample(eligible, n_images))

    images = list(chosen)
    rng.shuffle(images)
    image_row = {img: r for r, img in enumerate(images)}
    caption_pairs = []
    for img in chosen:
        for _, text in sorted(by_image[img])[:CAPTIONS_PER_IMAGE]:
            caption_pairs.append((text, image_row[img]))
    rng.shuffle(caption_pairs)

    image_paths = [f"{image_prefix}/{files[img]}" for img in images]
    captions = [text for text, _ in caption_pairs]
    key = {
        "n_images": len(images),
        "n_captions": len(captions),
        "caption_image": [row for _, row in caption_pairs],  # image row of each caption row
    }
    return image_paths, captions, key


def write_jsonl(path: Path, field: str, values: list[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps({field: v}, ensure_ascii=False) + "\n" for v in values)
    path.write_text(payload, encoding="utf-8")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nli", default="data/downloads/all-nli/triplet/dev-00000-of-00001.parquet")
    ap.add_argument("--coco-captions", default="data/downloads/coco/annotations/captions_train2017.json")
    ap.add_argument("--image-prefix", default="data/downloads/coco/train2017_slice")
    ap.add_argument("--pool-dir", default=f"data/eval_pools/{SPLIT}")
    ap.add_argument("--key", default=f"eval/{SPLIT}/answer_key.json")
    args = ap.parse_args()

    queries, candidates, nli_key = build_nli(read_triplets(Path(args.nli)), random.Random(SEED))
    images, captions, coco_key = build_coco(Path(args.coco_captions), args.image_prefix, random.Random(SEED + 1), N_COCO_IMAGES)

    pool_dir = Path(args.pool_dir)
    hashes = {
        "nli_queries": write_jsonl(pool_dir / "nli_queries.jsonl", "text", queries),
        "nli_candidates": write_jsonl(pool_dir / "nli_candidates.jsonl", "text", candidates),
        "coco_captions": write_jsonl(pool_dir / "coco_captions.jsonl", "text", captions),
        "coco_images": write_jsonl(pool_dir / "coco_images.jsonl", "image", images),
    }
    key = {"split": SPLIT, "seed": SEED, "pool_sha256": hashes, "nli": nli_key, "coco": coco_key}
    Path(args.key).write_text(json.dumps(key, separators=(",", ":")))
    print(json.dumps({
        "split": SPLIT,
        "nli_queries": nli_key["n_queries"],
        "nli_candidates": nli_key["n_candidates"],
        "nli_scored_queries": sum(1 for rel, _ in nli_key["queries"] if rel),
        "nli_triplets": len(nli_key["triplets"]),
        "coco_images": coco_key["n_images"],
        "coco_captions": coco_key["n_captions"],
    }))


if __name__ == "__main__":
    main()
