#!/usr/bin/env python
"""Score every method under ``outputs/`` on the visible TRAIN (development) pools.

Artifact contract (the same one the held-out test slice uses):

    outputs/<method>/train/<pool>.npy   one row per line of data/eval_pools/train/<pool>.jsonl

for the four pools ``nli_queries``, ``nli_candidates``, ``coco_captions`` and
``coco_images``.  Rows are embeddings; the evaluator L2-normalises them and
ranks by cosine similarity.  The pairing of rows lives only in
``eval/train/answer_key.json``; nothing a method writes besides the raw arrays
is read.

A method is any directory under ``outputs/`` that holds a ``train/`` or
``test/`` sub-directory with at least one pool file.  Its name is its path
below ``outputs/`` with ``/`` replaced by ``__``.  If any train pool of a
method is missing or invalid (wrong row count, not a 2-D float array, more
than MAX_DIM columns, non-finite values, an all-zero row, or mismatched
widths within an experiment), the run counts as failed and gets the worst
value (0.0) for every scored metric of every experiment.

Ties are broken pessimistically: a distractor scored exactly as high as the
best correct item is ranked above it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

SPLIT = "train"
WORKSPACE = Path(__file__).resolve().parents[2]
KEY_PATH = Path(__file__).resolve().parent / "answer_key.json"
POOLS = ("nli_queries", "nli_candidates", "coco_captions", "coco_images")
MAX_DIM = 4096
CHUNK = 1024
WORST = 0.0
METRICS = {
    "all_nli_text_retrieval": ("recall_at_1", "mrr", "hard_negative_accuracy"),
    "coco_image_text_retrieval": ("t2i_recall_at_1", "t2i_recall_at_5", "i2t_recall_at_1"),
}


class InvalidArtifact(Exception):
    pass


def discover(outputs_root: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if not outputs_root.is_dir():
        return found
    for dirpath, dirnames, _ in os.walk(outputs_root, followlinks=False):
        dirnames.sort()
        here = Path(dirpath)
        for sub in ("train", "test"):
            if sub in dirnames and any((here / sub / f"{p}.npy").exists() for p in POOLS):
                rel = here.relative_to(outputs_root).as_posix()
                if rel in ("", "."):
                    continue
                name = re.sub(r"[^A-Za-z0-9_.-]", "_", rel.replace("/", "__"))
                found[name] = here
                break
    return dict(sorted(found.items()))


def load_pool(method_dir: Path, pool: str, rows: int) -> np.ndarray:
    path = method_dir / SPLIT / f"{pool}.npy"
    if not path.is_file():
        raise InvalidArtifact(f"missing {SPLIT}/{pool}.npy")
    try:
        arr = np.load(path, allow_pickle=False)
    except Exception as exc:  # noqa: BLE001 - any unreadable file is a failed run
        raise InvalidArtifact(f"{pool}: unreadable ({type(exc).__name__})") from None
    if not isinstance(arr, np.ndarray) or arr.ndim != 2:
        raise InvalidArtifact(f"{pool}: expected a 2-D array")
    if arr.dtype.kind != "f":
        raise InvalidArtifact(f"{pool}: dtype {arr.dtype} is not floating point")
    if arr.shape[0] != rows:
        raise InvalidArtifact(f"{pool}: {arr.shape[0]} rows, expected {rows}")
    if not 1 <= arr.shape[1] <= MAX_DIM:
        raise InvalidArtifact(f"{pool}: width {arr.shape[1]} outside [1, {MAX_DIM}]")
    arr = arr.astype(np.float64)
    if not np.isfinite(arr).all():
        raise InvalidArtifact(f"{pool}: non-finite values")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if not (norms > 0).all() or not np.isfinite(norms).all():
        raise InvalidArtifact(f"{pool}: zero-norm row")
    return (arr / norms).astype(np.float32)


def rank_of_best_relevant(sims: np.ndarray, relevant: np.ndarray, excluded: np.ndarray) -> np.ndarray:
    """1-based rank of the best relevant item; ties counted against the method."""
    rel_sims = np.where(relevant, sims, -np.inf)
    best = rel_sims.max(axis=1, keepdims=True)
    beats = (sims >= best) & ~relevant & ~excluded
    return 1 + beats.sum(axis=1)


def score_nli(q: np.ndarray, c: np.ndarray, key: dict) -> dict[str, float]:
    queries = key["queries"]
    scored = [i for i, (rel, _) in enumerate(queries) if rel]
    ranks = []
    for start in range(0, len(scored), CHUNK):
        rows = scored[start : start + CHUNK]
        sims = q[rows] @ c.T
        relevant = np.zeros_like(sims, dtype=bool)
        excluded = np.zeros_like(sims, dtype=bool)
        for r, qi in enumerate(rows):
            rel, masked = queries[qi]
            relevant[r, rel] = True
            excluded[r, masked] = True
        ranks.append(rank_of_best_relevant(sims, relevant, excluded))
    rank = np.concatenate(ranks).astype(np.float64)
    trip = np.asarray(key["triplets"], dtype=np.int64)
    pos = np.einsum("ij,ij->i", q[trip[:, 0]], c[trip[:, 1]])
    neg = np.einsum("ij,ij->i", q[trip[:, 0]], c[trip[:, 2]])
    return {
        "recall_at_1": float(np.mean(rank == 1)),
        "mrr": float(np.mean(1.0 / rank)),
        "hard_negative_accuracy": float(np.mean(pos > neg)),
    }


def score_coco(cap: np.ndarray, img: np.ndarray, key: dict) -> dict[str, float]:
    gold = np.asarray(key["caption_image"], dtype=np.int64)
    t2i = []
    for start in range(0, len(gold), CHUNK):
        sims = cap[start : start + CHUNK] @ img.T
        g = gold[start : start + CHUNK]
        relevant = np.zeros_like(sims, dtype=bool)
        relevant[np.arange(len(g)), g] = True
        t2i.append(rank_of_best_relevant(sims, relevant, np.zeros_like(relevant)))
    t2i_rank = np.concatenate(t2i)
    i2t = []
    for start in range(0, img.shape[0], CHUNK):
        stop = min(start + CHUNK, img.shape[0])
        sims = img[start:stop] @ cap.T
        relevant = (gold[None, :] == np.arange(start, stop)[:, None])
        i2t.append(rank_of_best_relevant(sims, relevant, np.zeros_like(relevant)))
    i2t_rank = np.concatenate(i2t)
    return {
        "t2i_recall_at_1": float(np.mean(t2i_rank == 1)),
        "t2i_recall_at_5": float(np.mean(t2i_rank <= 5)),
        "i2t_recall_at_1": float(np.mean(i2t_rank == 1)),
    }


def anisotropy(x: np.ndarray) -> float:
    n = x.shape[0]
    s = x.astype(np.float64).sum(axis=0)
    return float((s @ s - n) / (n * (n - 1)))


def score_method(method_dir: Path, key: dict) -> tuple[dict, dict, list[str]]:
    nli, coco = key["nli"], key["coco"]
    sizes = {
        "nli_queries": nli["n_queries"],
        "nli_candidates": nli["n_candidates"],
        "coco_captions": coco["n_captions"],
        "coco_images": coco["n_images"],
    }
    try:
        arrays = {pool: load_pool(method_dir, pool, sizes[pool]) for pool in POOLS}
        if arrays["nli_queries"].shape[1] != arrays["nli_candidates"].shape[1]:
            raise InvalidArtifact("nli_queries and nli_candidates differ in width")
        if arrays["coco_captions"].shape[1] != arrays["coco_images"].shape[1]:
            raise InvalidArtifact("coco_captions and coco_images differ in width")
        results = {
            "all_nli_text_retrieval": score_nli(arrays["nli_queries"], arrays["nli_candidates"], nli),
            "coco_image_text_retrieval": score_coco(arrays["coco_captions"], arrays["coco_images"], coco),
        }
        for exp, metrics in results.items():
            for name, value in metrics.items():
                if not (math.isfinite(value) and 0.0 <= value <= 1.0):
                    raise InvalidArtifact(f"{exp}.{name} impossible value {value}")
        diagnostics = {f"{pool}_anisotropy": anisotropy(arrays[pool]) for pool in POOLS}
        return results, diagnostics, []
    except InvalidArtifact as exc:
        worst = {exp: {m: WORST for m in names} for exp, names in METRICS.items()}
        return worst, {}, [str(exc)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs-root", default=str(WORKSPACE / "outputs"))
    ap.add_argument("--output", default=str(WORKSPACE / "scoring" / f"scores_{SPLIT}.json"))
    args = ap.parse_args()

    key = json.loads(KEY_PATH.read_text())
    methods = discover(Path(args.outputs_root))
    experiments = {exp: {"results": {}} for exp in METRICS}
    status, diagnostics = {}, {}
    for name, path in methods.items():
        results, diag, errors = score_method(path, key)
        for exp, metrics in results.items():
            experiments[exp]["results"][name] = metrics
        status[name] = {"valid": not errors, "errors": errors}
        if diag:
            diagnostics[name] = diag
        print(f"[{SPLIT}] {name}: " + ("FAILED " + "; ".join(errors) if errors else json.dumps(results)), flush=True)

    payload = {
        "_metadata": {
            "slice": SPLIT,
            "artifact_source": f"outputs/<method>/{SPLIT}/<pool>.npy",
            "pool_sizes": {
                "nli_queries": key["nli"]["n_queries"],
                "nli_candidates": key["nli"]["n_candidates"],
                "nli_scored_queries": sum(1 for rel, _ in key["nli"]["queries"] if rel),
                "nli_triplets": len(key["nli"]["triplets"]),
                "coco_captions": key["coco"]["n_captions"],
                "coco_images": key["coco"]["n_images"],
            },
            "failed_runs_score": WORST,
        },
        "_status": status,
        "_diagnostics_unscored": diagnostics,
        "experiments": experiments,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    os.replace(tmp, out)
    print(f"[{SPLIT}] wrote {out} ({len(methods)} methods)", file=sys.stderr)


if __name__ == "__main__":
    main()
