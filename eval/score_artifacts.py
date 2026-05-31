#!/usr/bin/env python
"""Score saved embedding artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

try:
    import numpy as np
except ModuleNotFoundError:  # Bare login-node Python may not have the container deps.
    np = None


WORKSPACE = Path("/home/user")

CANONICAL_ALIASES = {
    "outputs/lco_emb/base": "qwen2_5_vl_base",
    "outputs/lco_emb/lco_text_lora": "lco_emb_text_lora",
    "outputs/baseline/base": "standalone_base_baseline",
    "outputs/projection_text_projection/linear_projection_text": "linear_projection_text",
}


def load_metrics(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def require_finite_metric(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} is not finite: {value}")
    return value


def checked_metrics(experiment: str, metrics: dict[str, float]) -> dict[str, float]:
    return {key: require_finite_metric(f"{experiment}.{key}", value) for key, value in metrics.items()}


def normalize(emb: np.ndarray) -> np.ndarray:
    emb = np.asarray(emb, dtype=np.float64)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / np.maximum(norms, 1e-12)


def retrieval_metrics(query: np.ndarray, docs: np.ndarray) -> dict[str, float]:
    query = normalize(query)
    docs = normalize(docs)
    sims = query @ docs.T
    ranks = np.argsort(-sims, axis=1)
    gold = np.arange(sims.shape[0])
    top5_width = min(5, ranks.shape[1])
    rank_positions = np.array([np.where(ranks[i] == i)[0][0] + 1 for i in range(len(gold))], dtype=np.float64)
    reciprocal = np.array([1.0 / rank for rank in rank_positions])
    ndcg10 = np.mean(
        [
            1.0 / math.log2(np.where(ranks[i, :10] == i)[0][0] + 2)
            if i in ranks[i, :10]
            else 0.0
            for i in range(len(gold))
        ]
    )
    return {
        "recall_at_1": float(np.mean(ranks[:, 0] == gold)),
        "recall_at_5": float(np.mean([i in ranks[i, :top5_width] for i in range(len(gold))])),
        "mrr": float(reciprocal.mean()),
        "median_rank": float(np.median(rank_positions)),
        "ndcg_at_10": float(ndcg10),
    }


def anisotropy(emb: np.ndarray) -> float:
    norm = normalize(emb)
    sim = norm @ norm.T
    n_items = sim.shape[0]
    if n_items < 2:
        raise ValueError("Need at least two embeddings for anisotropy")
    return float((sim.sum() - np.trace(sim)) / (n_items * (n_items - 1)))


def positive_margin(anchor: np.ndarray, positive: np.ndarray, negative: np.ndarray) -> float:
    anchor = normalize(anchor)
    positive = normalize(positive)
    negative = normalize(negative)
    return float(np.mean(np.sum(anchor * positive, axis=1) - np.sum(anchor * negative, axis=1)))


def positive_gt_negative_rate(anchor: np.ndarray, positive: np.ndarray, negative: np.ndarray) -> float:
    anchor = normalize(anchor)
    positive = normalize(positive)
    negative = normalize(negative)
    return float(np.mean(np.sum(anchor * positive, axis=1) > np.sum(anchor * negative, axis=1)))


def load_npz(path: Path, keys: tuple[str, ...]) -> dict[str, np.ndarray] | None:
    if np is None or not path.exists():
        return None
    with np.load(path) as data:
        arrays = {key: np.asarray(data[key]) for key in keys}
    lengths = {array.shape[0] for array in arrays.values()}
    if len(lengths) != 1:
        raise ValueError(f"{path} arrays disagree on item count: {sorted(lengths)}")
    return arrays


def collect_run(run_dir: Path) -> dict[str, dict[str, float]]:
    metrics = load_metrics(run_dir / "metrics.json")
    results: dict[str, dict[str, float]] = {}
    text_arrays = load_npz(run_dir / "text_triplet_embeddings.npz", ("anchor", "positive", "negative"))
    if text_arrays is not None:
        text = retrieval_metrics(text_arrays["anchor"], text_arrays["positive"])
        results["all_nli_text_retrieval"] = checked_metrics("all_nli_text_retrieval", {
            "recall_at_1": text["recall_at_1"],
            "recall_at_5": text["recall_at_5"],
            "mrr": text["mrr"],
            "positive_margin": positive_margin(text_arrays["anchor"], text_arrays["positive"], text_arrays["negative"]),
            "positive_gt_negative_rate": positive_gt_negative_rate(text_arrays["anchor"], text_arrays["positive"], text_arrays["negative"]),
            "anisotropy": anisotropy(text_arrays["anchor"]),
        })
    elif "text_retrieval" in metrics:
        text = metrics["text_retrieval"]
        results["all_nli_text_retrieval"] = checked_metrics("all_nli_text_retrieval", {
            "recall_at_1": text["recall_at_1"],
            "mrr": text["mrr"],
            "positive_margin": metrics["text_positive_margin"],
            "anisotropy": metrics["text_anisotropy"],
        })

    coco_arrays = load_npz(run_dir / "coco_embeddings.npz", ("image", "text"))
    if coco_arrays is not None:
        coco = retrieval_metrics(coco_arrays["text"], coco_arrays["image"])
        results["coco_image_text_transfer"] = checked_metrics("coco_image_text_transfer", {
            "recall_at_1": coco["recall_at_1"],
            "recall_at_5": coco["recall_at_5"],
            "ndcg_at_10": coco["ndcg_at_10"],
            "median_rank": coco["median_rank"],
            "image_anisotropy": anisotropy(coco_arrays["image"]),
        })
    elif "coco_image_text_retrieval" in metrics:
        coco = metrics["coco_image_text_retrieval"]
        results["coco_image_text_transfer"] = checked_metrics("coco_image_text_transfer", {
            "recall_at_1": coco["recall_at_1"],
            "ndcg_at_10": coco["ndcg_at_10"],
            "image_anisotropy": metrics["image_anisotropy"],
        })
    return results


def sanitize_name(raw: str) -> str:
    cleaned = [ch if ch.isalnum() else "_" for ch in raw.strip()]
    return "".join(cleaned).strip("_") or "method"


def method_name_for(path: Path) -> str:
    resolved = path.resolve()
    try:
        rel = resolved.relative_to(WORKSPACE).as_posix()
    except ValueError:
        rel = resolved.as_posix()
    if rel in CANONICAL_ALIASES:
        return CANONICAL_ALIASES[rel]
    parts = Path(rel).parts
    if parts and parts[0] == "outputs":
        if path.name == "base" and len(parts) > 2:
            return sanitize_name("__".join(parts[1:]))
        return sanitize_name(path.name)
    return sanitize_name("__".join(parts))


def has_artifacts(path: Path) -> bool:
    return (path / "metrics.json").exists()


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
            resolved = path.resolve()
            try:
                rel = resolved.relative_to(WORKSPACE).as_posix()
            except ValueError:
                rel = resolved.as_posix()
            rel_name = sanitize_name(rel)
            discovered[rel_name] = path

    return dict(sorted(discovered.items()))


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
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    roots = [Path(path) for path in args.output_root] if args.output_root else default_roots(args)
    method_dirs = discover_method_dirs(roots)
    method_dirs.update(parse_method_dir(args.method_dir))

    experiments: dict[str, dict[str, dict[str, float]]] = {}
    for method_name, path in method_dirs.items():
        for exp_name, metrics in collect_run(path).items():
            experiments.setdefault(exp_name, {"results": {}})["results"][method_name] = metrics

    if not experiments:
        raise FileNotFoundError("No evaluation metrics found. Run scripts/method.sh or scripts/run.sh before evaluating.")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({"experiments": experiments}, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
