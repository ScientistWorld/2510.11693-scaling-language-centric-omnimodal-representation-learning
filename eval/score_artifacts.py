#!/usr/bin/env python
"""Score saved embedding artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lco-dir", default="outputs/lco_emb/lco_text_lora")
    parser.add_argument("--base-dir", default="outputs/lco_emb/base")
    parser.add_argument("--baseline-dir", default="outputs/baseline/base")
    parser.add_argument("--projection-dir", default="outputs/projection_text_projection/linear_projection_text")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    method_dirs = {
        "qwen2_5_vl_base": Path(args.base_dir),
        "lco_emb_text_lora": Path(args.lco_dir),
    }
    if Path(args.baseline_dir).exists():
        method_dirs["standalone_base_baseline"] = Path(args.baseline_dir)
    if Path(args.projection_dir).exists():
        method_dirs["linear_projection_text"] = Path(args.projection_dir)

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
