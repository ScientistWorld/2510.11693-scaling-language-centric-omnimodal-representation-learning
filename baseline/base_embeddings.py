#!/usr/bin/env python
"""Write baseline artifacts from the unadapted generative backbone."""

from __future__ import annotations

import argparse
from pathlib import Path

from method.train_lco import load_backbone, save_eval_artifacts, set_seed
import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="data/downloads/qwen2.5-vl-3b-instruct")
    parser.add_argument("--eval-triplets", default="data/downloads/all-nli/triplet/dev-00000-of-00001.parquet")
    parser.add_argument("--coco-captions", default="data/downloads/coco/annotations/captions_val2017.json")
    parser.add_argument("--coco-images", default="data/downloads/coco/val2017")
    parser.add_argument("--output-dir", default="outputs/baseline")
    parser.add_argument("--eval-limit", type=int, default=512)
    parser.add_argument("--coco-limit", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--image-batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, processor = load_backbone(args.model, device)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    save_eval_artifacts(args, model, tokenizer, processor, "base", Path(args.output_dir))


if __name__ == "__main__":
    main()
