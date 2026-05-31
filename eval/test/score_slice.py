#!/usr/bin/env python
"""Score the held-out test slice from saved embedding artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


WORKSPACE = Path("/home/user")
SLICE = "test"
TRAIN_FRACTION = 0.45
TEST_FRACTION = 0.45
TRAIN_SPLIT_SALT = "lco-emb-visible-train-v1"
TEST_SPLIT_SALT = "lco-emb-heldout-test-v1"

CANONICAL_ALIASES = {
    "outputs/lco_emb/base": "qwen2_5_vl_base",
    "outputs/lco_emb/lco_text_lora": "lco_emb_text_lora",
    "outputs/baseline/base": "standalone_base_baseline",
    "outputs/projection_text_projection/linear_projection_text": "linear_projection_text",
}


def finite_float(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} is not finite: {value}")
    return value


def normalize(emb: np.ndarray) -> np.ndarray:
    emb = np.asarray(emb, dtype=np.float64)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / np.maximum(norms, 1e-12)


def stable_hash_index(index: int, salt: str) -> int:
    digest = hashlib.blake2b(f"{salt}:{index}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def test_indices(n_items: int) -> np.ndarray:
    if n_items < 4:
        raise ValueError(f"Need at least 4 artifacts to split, got {n_items}")
    train_count = max(2, int(math.floor(n_items * TRAIN_FRACTION)))
    test_count = max(2, int(math.floor(n_items * TEST_FRACTION)))
    train_ordered = sorted(range(n_items), key=lambda idx: stable_hash_index(idx, TRAIN_SPLIT_SALT))
    train_set = set(train_ordered[:train_count])
    candidates = [idx for idx in range(n_items) if idx not in train_set]
    if len(candidates) < test_count:
        raise ValueError(f"Need {test_count} held-out artifacts, got {len(candidates)}")
    ordered = sorted(candidates, key=lambda idx: stable_hash_index(idx, TEST_SPLIT_SALT))
    return np.array(sorted(ordered[:test_count]), dtype=np.int64)


def retrieval_metrics(query: np.ndarray, docs: np.ndarray) -> dict[str, float]:
    query = normalize(query)
    docs = normalize(docs)
    sims = query @ docs.T
    ranks = np.argsort(-sims, axis=1)
    gold = np.arange(sims.shape[0])
    top1 = np.mean(ranks[:, 0] == gold)
    top5_width = min(5, ranks.shape[1])
    top5 = np.mean([i in ranks[i, :top5_width] for i in range(len(gold))])
    rank_positions = np.array([np.where(ranks[i] == i)[0][0] + 1 for i in range(len(gold))], dtype=np.float64)
    reciprocal = np.array([1.0 / (np.where(ranks[i] == i)[0][0] + 1) for i in range(len(gold))])
    ndcg10 = np.mean(
        [
            1.0 / math.log2(np.where(ranks[i, :10] == i)[0][0] + 2)
            if i in ranks[i, :10]
            else 0.0
            for i in range(len(gold))
        ]
    )
    return {
        "recall_at_1": finite_float("recall_at_1", top1),
        "recall_at_5": finite_float("recall_at_5", top5),
        "mrr": finite_float("mrr", reciprocal.mean()),
        "median_rank": finite_float("median_rank", np.median(rank_positions)),
        "ndcg_at_10": finite_float("ndcg_at_10", ndcg10),
    }


def anisotropy(emb: np.ndarray) -> float:
    norm = normalize(emb)
    sim = norm @ norm.T
    n_items = sim.shape[0]
    if n_items < 2:
        raise ValueError("Need at least two embeddings for anisotropy")
    return finite_float("anisotropy", (sim.sum() - np.trace(sim)) / (n_items * (n_items - 1)))


def positive_margin(anchor: np.ndarray, positive: np.ndarray, negative: np.ndarray) -> float:
    anchor = normalize(anchor)
    positive = normalize(positive)
    negative = normalize(negative)
    pos = np.sum(anchor * positive, axis=1)
    neg = np.sum(anchor * negative, axis=1)
    return finite_float("positive_margin", np.mean(pos - neg))


def positive_gt_negative_rate(anchor: np.ndarray, positive: np.ndarray, negative: np.ndarray) -> float:
    anchor = normalize(anchor)
    positive = normalize(positive)
    negative = normalize(negative)
    pos = np.sum(anchor * positive, axis=1)
    neg = np.sum(anchor * negative, axis=1)
    return finite_float("positive_gt_negative_rate", np.mean(pos > neg))


def load_npz_slice(path: Path, keys: tuple[str, ...]) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        arrays = {key: np.asarray(data[key]) for key in keys}
    lengths = {array.shape[0] for array in arrays.values()}
    if len(lengths) != 1:
        raise ValueError(f"{path} arrays disagree on item count: {sorted(lengths)}")
    indices = test_indices(next(iter(lengths)))
    return {key: array[indices] for key, array in arrays.items()}


def collect_run(run_dir: Path) -> dict[str, dict[str, float]]:
    results: dict[str, dict[str, float]] = {}

    text_path = run_dir / "text_triplet_embeddings.npz"
    if text_path.exists():
        text = load_npz_slice(text_path, ("anchor", "positive", "negative"))
        retrieval = retrieval_metrics(text["anchor"], text["positive"])
        results["all_nli_text_retrieval"] = {
            "recall_at_1": retrieval["recall_at_1"],
            "recall_at_5": retrieval["recall_at_5"],
            "mrr": retrieval["mrr"],
            "positive_margin": positive_margin(text["anchor"], text["positive"], text["negative"]),
            "positive_gt_negative_rate": positive_gt_negative_rate(text["anchor"], text["positive"], text["negative"]),
            "anisotropy": anisotropy(text["anchor"]),
        }

    coco_path = run_dir / "coco_embeddings.npz"
    if coco_path.exists():
        coco = load_npz_slice(coco_path, ("image", "text"))
        retrieval = retrieval_metrics(coco["text"], coco["image"])
        results["coco_image_text_transfer"] = {
            "recall_at_1": retrieval["recall_at_1"],
            "recall_at_5": retrieval["recall_at_5"],
            "ndcg_at_10": retrieval["ndcg_at_10"],
            "median_rank": retrieval["median_rank"],
            "image_anisotropy": anisotropy(coco["image"]),
        }

    return results


def sanitize_name(raw: str) -> str:
    cleaned = [ch if ch.isalnum() else "_" for ch in raw.strip()]
    return "".join(cleaned).strip("_") or "method"


def method_name_for(path: Path) -> str:
    rel = path.resolve().relative_to(WORKSPACE).as_posix()
    if rel in CANONICAL_ALIASES:
        return CANONICAL_ALIASES[rel]
    parts = Path(rel).parts
    if parts and parts[0] == "outputs":
        if path.name == "base" and len(parts) > 2:
            return sanitize_name("__".join(parts[1:]))
        return sanitize_name(path.name)
    return sanitize_name("__".join(parts))


def has_artifacts(path: Path) -> bool:
    return (path / "text_triplet_embeddings.npz").exists() or (path / "coco_embeddings.npz").exists()


def discover_method_dirs(roots: list[Path]) -> dict[str, Path]:
    discovered: dict[str, Path] = {}
    collisions: dict[str, list[Path]] = {}

    for root in sorted({p.resolve() for p in roots}):
        if not root.exists():
            continue
        candidates = [root] if root.is_dir() else []
        if root.is_dir():
            candidates.extend(p for p in root.rglob("*") if p.is_dir())
        for candidate in sorted(candidates):
            if not has_artifacts(candidate):
                continue
            name = method_name_for(candidate)
            if name in discovered and discovered[name] != candidate:
                collisions.setdefault(name, [discovered[name]]).append(candidate)
                continue
            discovered[name] = candidate

    for name, paths in collisions.items():
        discovered.pop(name, None)
        for path in paths:
            rel_name = sanitize_name(path.resolve().relative_to(WORKSPACE).as_posix())
            discovered[rel_name] = path

    return dict(sorted(discovered.items()))


def load_required_methods(path: Path | None) -> set[str] | None:
    if path is None or not path.exists():
        return None
    data = json.loads(path.read_text())
    experiments = data.get("experiments", data)
    required: set[str] = set()
    for exp_data in experiments.values():
        if not isinstance(exp_data, dict):
            continue
        methods = exp_data.get("results", exp_data)
        if isinstance(methods, dict):
            required.update(name for name in methods if not name.startswith("_"))
    return required or None


def default_roots(args: argparse.Namespace) -> list[Path]:
    explicit_dirs = [Path(args.base_dir), Path(args.lco_dir), Path(args.baseline_dir), Path(args.projection_dir)]
    return sorted({path.parent for path in explicit_dirs})


def parse_method_dir(values: list[str]) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"--method-dir must be NAME=PATH, got {value!r}")
        name, raw_path = value.split("=", 1)
        parsed[sanitize_name(name)] = Path(raw_path)
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lco-dir", default="outputs/lco_emb/lco_text_lora")
    parser.add_argument("--base-dir", default="outputs/lco_emb/base")
    parser.add_argument("--baseline-dir", default="outputs/baseline/base")
    parser.add_argument("--projection-dir", default="outputs/projection_text_projection/linear_projection_text")
    parser.add_argument("--output-root", action="append", default=[])
    parser.add_argument("--method-dir", action="append", default=[], help="Additional method artifact directory as NAME=PATH.")
    parser.add_argument("--require-methods-from", default=None, help="Optional scores JSON whose method keys must all be scored.")
    parser.add_argument("--output", default="scoring/scores_test.json")
    args = parser.parse_args()

    roots = [Path(path) for path in args.output_root] if args.output_root else default_roots(args)
    method_dirs = discover_method_dirs(roots)
    method_dirs.update(parse_method_dir(args.method_dir))

    required = load_required_methods(Path(args.require_methods_from) if args.require_methods_from else None)
    if required is not None:
        missing = sorted(required - set(method_dirs))
        if missing:
            raise FileNotFoundError(f"Missing artifact directories for required methods: {missing}")
        method_dirs = {name: method_dirs[name] for name in sorted(required)}

    experiments: dict[str, dict[str, dict[str, float]]] = {}
    for method_name, path in method_dirs.items():
        for exp_name, metrics in collect_run(path).items():
            experiments.setdefault(exp_name, {"results": {}})["results"][method_name] = metrics

    if not experiments:
        raise FileNotFoundError("No evaluation artifacts found under the configured output roots.")

    payload = {
        "_metadata": {
            "slice": SLICE,
            "split": "disjoint_hash_partition",
            "test_fraction": TEST_FRACTION,
            "artifact_source": "saved_embeddings",
        },
        "experiments": experiments,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
