#!/usr/bin/env python
"""Score saved embedding artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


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


def collect_run(run_dir: Path) -> dict[str, dict[str, float]]:
    metrics = load_metrics(run_dir / "metrics.json")
    results: dict[str, dict[str, float]] = {}
    if "text_retrieval" in metrics:
        text = metrics["text_retrieval"]
        results["all_nli_text_retrieval"] = checked_metrics("all_nli_text_retrieval", {
            "recall_at_1": text["recall_at_1"],
            "mrr": text["mrr"],
            "positive_margin": metrics["text_positive_margin"],
            "anisotropy": metrics["text_anisotropy"],
        })
    if "coco_image_text_retrieval" in metrics:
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
