#!/usr/bin/env python
"""Paired bootstrap of every variant against the reference on the same items.

Recomputes per-item outcomes (NLI query rank, triplet hit, COCO caption->image
rank, image->caption rank) with the split's own scorer helpers, then resamples
items with replacement (COCO: whole images with their five captions, so the
two directions stay paired) and reports the weighted rank proxy difference
    0.4 * (dR@1 + 0.5 dMRR + 0.5 dHN) + 0.6 * (dT2I@1 + 0.5 dT2I@5 + 0.75 dI2T@1)
with a 95% interval and the share of resamples where the variant wins.

Usage: paired_test.py --split test --runs DIR [DIR ...] --reference outputs/lco_emb_text_lora
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def scorer(split: str):
    spec = importlib.util.spec_from_file_location(f"score_{split}", ROOT / "eval" / split / "score.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def per_item(sc, run: Path, key: dict) -> dict:
    nk, ck = key["nli"], key["coco"]
    q = sc.load_pool(run, "nli_queries", nk["n_queries"])
    c = sc.load_pool(run, "nli_candidates", nk["n_candidates"])
    cap = sc.load_pool(run, "coco_captions", ck["n_captions"])
    img = sc.load_pool(run, "coco_images", ck["n_images"])
    queries = nk["queries"]
    scored = [i for i, (rel, _) in enumerate(queries) if rel]
    ranks = []
    for s in range(0, len(scored), sc.CHUNK):
        rows = scored[s : s + sc.CHUNK]
        sims = q[rows] @ c.T
        rel_m = np.zeros_like(sims, dtype=bool)
        exc_m = np.zeros_like(sims, dtype=bool)
        for r, qi in enumerate(rows):
            rel, masked = queries[qi]
            rel_m[r, rel] = True
            exc_m[r, masked] = True
        ranks.append(sc.rank_of_best_relevant(sims, rel_m, exc_m))
    nli_rank = np.concatenate(ranks).astype(np.float64)
    trip = np.asarray(nk["triplets"], dtype=np.int64)
    hn = (np.einsum("ij,ij->i", q[trip[:, 0]], c[trip[:, 1]]) > np.einsum("ij,ij->i", q[trip[:, 0]], c[trip[:, 2]]))
    gold = np.asarray(ck["caption_image"], dtype=np.int64)
    t2i = []
    for s in range(0, len(gold), sc.CHUNK):
        sims = cap[s : s + sc.CHUNK] @ img.T
        g = gold[s : s + sc.CHUNK]
        rel_m = np.zeros_like(sims, dtype=bool)
        rel_m[np.arange(len(g)), g] = True
        t2i.append(sc.rank_of_best_relevant(sims, rel_m, np.zeros_like(rel_m)))
    t2i_rank = np.concatenate(t2i)
    i2t = []
    for s in range(0, img.shape[0], sc.CHUNK):
        e = min(s + sc.CHUNK, img.shape[0])
        sims = img[s:e] @ cap.T
        rel_m = gold[None, :] == np.arange(s, e)[:, None]
        i2t.append(sc.rank_of_best_relevant(sims, rel_m, np.zeros_like(rel_m)))
    i2t_rank = np.concatenate(i2t)
    n_img = img.shape[0]
    # per-image sums of caption outcomes (cluster bootstrap unit)
    t2i1 = np.bincount(gold, weights=(t2i_rank == 1).astype(np.float64), minlength=n_img)
    t2i5 = np.bincount(gold, weights=(t2i_rank <= 5).astype(np.float64), minlength=n_img)
    return {
        "r1": (nli_rank == 1).astype(np.float64),
        "mrr": 1.0 / nli_rank,
        "hn": hn.astype(np.float64),
        "t2i1": t2i1,
        "t2i5": t2i5,
        "ncap": np.bincount(gold, minlength=n_img).astype(np.float64),
        "i2t1": (i2t_rank == 1).astype(np.float64),
    }


def proxy_parts(d: dict, iq, it, ii) -> np.ndarray:
    """Weighted proxy for index sets (queries, triplets, images); vectorised over rows."""
    nli = d["r1"][iq].mean(-1) + 0.5 * d["mrr"][iq].mean(-1) + 0.5 * d["hn"][it].mean(-1)
    ncap = d["ncap"][ii].sum(-1)
    coco = d["t2i1"][ii].sum(-1) / ncap + 0.5 * d["t2i5"][ii].sum(-1) / ncap + 0.75 * d["i2t1"][ii].mean(-1)
    return 0.4 * nli + 0.6 * coco


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--reference", default="outputs/lco_emb_text_lora")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--json-out", required=True)
    args = ap.parse_args()
    sc = scorer(args.split)
    key = json.loads((ROOT / "eval" / args.split / "answer_key.json").read_text())
    ref = per_item(sc, Path(args.reference), key)
    rng = np.random.default_rng(0)
    nq, nt, ni = len(ref["r1"]), len(ref["hn"]), len(ref["i2t1"])
    iq = rng.integers(0, nq, size=(args.boot, nq))
    it = rng.integers(0, nt, size=(args.boot, nt))
    ii = rng.integers(0, ni, size=(args.boot, ni))
    full = (np.arange(nq), np.arange(nt), np.arange(ni))
    ref_full = proxy_parts(ref, *full)
    ref_boot = np.concatenate([proxy_parts(ref, iq[b : b + 100], it[b : b + 100], ii[b : b + 100]) for b in range(0, args.boot, 100)])
    out = {}
    print(f"| variant ({args.split}) | proxy diff | 95% CI | P(variant > reference) |")
    print("|---|---|---|---|")
    for run in args.runs:
        name = Path(run).name
        try:
            d = per_item(sc, Path(run), key)
        except Exception as exc:  # invalid artifacts: report and move on
            print(f"| {name} | invalid: {exc} | | |")
            continue
        diff = proxy_parts(d, *full) - ref_full
        boot = np.concatenate([proxy_parts(d, iq[b : b + 100], it[b : b + 100], ii[b : b + 100]) for b in range(0, args.boot, 100)]) - ref_boot
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out[name] = {"proxy_diff": float(diff), "ci95": [float(lo), float(hi)], "p_win": float((boot > 0).mean())}
        print(f"| {name} | {diff:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {(boot > 0).mean():.3f} |", flush=True)
    Path(args.json_out).write_text(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
