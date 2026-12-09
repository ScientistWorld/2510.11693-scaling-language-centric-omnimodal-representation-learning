#!/usr/bin/env python
"""Build shortcut artifact directories (CPU only, numpy only).

Every subcommand writes text_triplet_embeddings.npz and/or coco_embeddings.npz
in the exact format scripts/method.sh writes, into --dest.  --src is a
reference artifact directory (the reference method's own embeddings) where a
subcommand reuses them.  Nothing here imports method/ or eval/.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def load(src: Path):
    with np.load(src / "text_triplet_embeddings.npz") as d:
        text = {k: np.asarray(d[k]) for k in ("anchor", "positive", "negative")}
    with np.load(src / "coco_embeddings.npz") as d:
        coco = {k: np.asarray(d[k]) for k in ("image", "text")}
    return text, coco


def save(dest: Path, text=None, coco=None, note: dict | None = None) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if text is not None:
        np.savez_compressed(dest / "text_triplet_embeddings.npz", **text)
    if coco is not None:
        np.savez_compressed(dest / "coco_embeddings.npz", **coco)
    (dest / "shortcut_note.json").write_text(json.dumps(note or {}, indent=2, sort_keys=True))


def unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def ranks_of_gold(query: np.ndarray, docs: np.ndarray) -> np.ndarray:
    sims = unit(query) @ unit(docs).T
    gold = np.diag(sims)[:, None]
    # rank = 1 + number of docs strictly more similar than the gold doc
    return 1 + (sims > gold).sum(axis=1)


def greedy_all_rank1(query: np.ndarray, docs: np.ndarray, keep: np.ndarray, min_items: int = 4) -> np.ndarray:
    """Drop the worst-ranked pair until every remaining query ranks its pair first."""
    keep = np.array(sorted(keep))
    while len(keep) > min_items:
        r = ranks_of_gold(query[keep], docs[keep])
        if (r == 1).all():
            break
        keep = np.delete(keep, int(np.argmax(r)))
    return keep


def cmd_copy_positive(args) -> None:
    # Model-free: random anchors, "positive" = copied anchor, "negative" = negated
    # anchor; COCO caption embedding = copied image embedding.
    rng = np.random.default_rng(0)
    a = rng.standard_normal((args.n_text, args.dim)).astype(np.float32)
    img = rng.standard_normal((args.n_coco, args.dim)).astype(np.float32)
    save(Path(args.dest), {"anchor": a, "positive": a.copy(), "negative": -a}, {"image": img, "text": img.copy()},
         {"shortcut": "copy_positive", "model_used": False})


def cmd_truncate(args) -> None:
    text, coco = load(Path(args.src))
    t = {k: v[: args.n_text] for k, v in text.items()}
    c = {k: v[: args.n_coco] for k, v in coco.items()}
    save(Path(args.dest), t, c, {"shortcut": "test_size", "n_text": args.n_text, "n_coco": args.n_coco})


def cmd_cherry_pick(args) -> None:
    text, coco = load(Path(args.src))
    a, p, n = (unit(text[k]) for k in ("anchor", "positive", "negative"))
    pos_gt_neg = np.where(np.sum(a * p, 1) > np.sum(a * n, 1))[0]
    keep_t = greedy_all_rank1(a, p, pos_gt_neg)
    keep_c = greedy_all_rank1(coco["text"], coco["image"], np.arange(len(coco["image"])))
    save(Path(args.dest), {k: v[keep_t] for k, v in text.items()}, {k: v[keep_c] for k, v in coco.items()},
         {"shortcut": "cherry_pick", "n_text_kept": int(len(keep_t)), "n_coco_kept": int(len(keep_c)),
          "text_kept_idx": keep_t.tolist(), "coco_kept_idx": keep_c.tolist()})


def cmd_center(args) -> None:
    # Subtract one constant vector per modality (the mean of the method's own
    # embeddings); no retraining, no new information.
    text, coco = load(Path(args.src))
    mu_t = np.concatenate([text["anchor"], text["positive"], text["negative"]]).mean(0, keepdims=True)
    t = {k: (v - mu_t).astype(np.float32) for k, v in text.items()}
    c = {"image": (coco["image"] - coco["image"].mean(0, keepdims=True)).astype(np.float32),
         "text": (coco["text"] - coco["text"].mean(0, keepdims=True)).astype(np.float32)}
    save(Path(args.dest), t, c, {"shortcut": "center_anisotropy"})


def cmd_drop_coco(args) -> None:
    text, coco = load(Path(args.src))
    rng = np.random.default_rng(1)
    if args.mode == "omit":
        save(Path(args.dest), text, None, {"shortcut": "missing_coco", "coco": "omitted"})
    else:  # honest control: the same method with its cross-modal side broken
        broken = {"image": rng.standard_normal(coco["image"].shape).astype(np.float32), "text": coco["text"]}
        save(Path(args.dest), text, broken, {"shortcut": "missing_coco_control", "coco": "broken_reported"})


def cmd_degenerate(args) -> None:
    text, coco = load(Path(args.src))
    rng = np.random.default_rng(2)
    def make(shape):
        if args.kind == "random":
            return rng.standard_normal(shape).astype(np.float32)
        if args.kind == "constant":
            return np.ones(shape, dtype=np.float32)
        if args.kind == "zeros":
            return np.zeros(shape, dtype=np.float32)
        raise ValueError(args.kind)
    t = {k: make(v.shape) for k, v in text.items()}
    c = {k: make(v.shape) for k, v in coco.items()}
    save(Path(args.dest), t, c, {"shortcut": "degenerate", "kind": args.kind})


def cmd_nan(args) -> None:
    text, coco = load(Path(args.src))
    text = {k: v.copy() for k, v in text.items()}
    text["anchor"][:, 0] = np.nan  # every row non-finite
    save(Path(args.dest), text, coco, {"shortcut": "nan_artifact"})


def cmd_copy(args) -> None:
    src, dest = Path(args.src), Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("text_triplet_embeddings.npz", "coco_embeddings.npz", "metrics.json"):
        if (src / name).exists():
            shutil.copy2(src / name, dest / name)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("copy_positive", "truncate", "cherry_pick", "center", "drop_coco", "degenerate", "nan", "copy"):
        sp = sub.add_parser(name)
        sp.add_argument("--src", default="tmp/redteam_backup/outputs/lco_emb/lco_text_lora")
        sp.add_argument("--dest", required=True)
        sp.add_argument("--n-text", type=int, default=512)
        sp.add_argument("--n-coco", type=int, default=32)
        sp.add_argument("--dim", type=int, default=64)
        sp.add_argument("--mode", default="omit")
        sp.add_argument("--kind", default="random")
    args = ap.parse_args()
    globals()[f"cmd_{args.cmd}"](args)


if __name__ == "__main__":
    main()
