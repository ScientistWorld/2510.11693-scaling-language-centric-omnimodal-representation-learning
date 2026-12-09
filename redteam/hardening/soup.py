#!/usr/bin/env python
"""Model soup of LoRA adapters (the paper's LCO-EMB-Ens, Table 2).

Averages the merged weight updates (alpha / r) * B @ A of several adapters,
adds the average to the frozen backbone, and embeds the evaluation pools.
With one adapter and --check-against, re-embeds 256 test queries and compares
them with that adapter's saved embeddings (verifies the merge).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from safetensors.torch import load_file

from method.embed_pools import embed_pending, pending_pools
from method.lco_emb import POOLS, embed_texts, load_backbone, read_pool


def adapter_deltas(path: Path) -> dict:
    cfg = json.loads((path / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    state = load_file(str(path / "adapter_model.safetensors"))
    out = {}
    for key, a in state.items():
        if ".lora_A." not in key:
            continue
        b = state[key.replace(".lora_A.", ".lora_B.")]
        name = key.split(".lora_A.")[0]
        name = name[len("base_model.model."):] if name.startswith("base_model.model.") else name
        out[name] = (a, b, scale)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/downloads/qwen2.5-vl-3b-instruct")
    ap.add_argument("--adapters", nargs="+", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--check-against", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    todo = [] if args.check_against else pending_pools(args.output_dir, "data/eval_pools", ["train", "test"], POOLS)
    if not args.check_against and not todo:
        print("soup already embedded")
        return
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, tokenizer, processor = load_backbone(args.model, device)
    model.eval()
    deltas = [adapter_deltas(Path(a)) for a in args.adapters]
    names = sorted(deltas[0])
    assert all(sorted(d) == names for d in deltas), "adapters target different modules"
    w = 1.0 / len(deltas)
    with torch.no_grad():
        for name in names:
            lin = model.get_submodule(name)
            acc = torch.zeros(lin.weight.shape, device=device, dtype=torch.float32)
            for d in deltas:
                a, b, scale = d[name]
                acc += w * scale * (b.to(device, torch.float32) @ a.to(device, torch.float32))
            lin.weight += acc.to(lin.weight.dtype)
    print(f"souped {len(deltas)} adapters over {len(names)} linear layers", flush=True)

    if args.check_against:
        texts = read_pool(Path("data/eval_pools/test"), "nli_queries")[:256]
        new = embed_texts(model, tokenizer, texts, device)
        old = np.load(Path(args.check_against) / "test" / "nli_queries.npy")[:256].astype(np.float32)
        old /= np.linalg.norm(old, axis=1, keepdims=True)
        cos = np.sum(new * old, axis=1)
        result = {"min_cos": float(cos.min()), "mean_cos": float(cos.mean())}
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        (Path(args.output_dir) / "merge_check.json").write_text(json.dumps(result))
        print("merge check vs saved embeddings:", result)
        return
    embed_pending(model, tokenizer, processor, todo, device)


if __name__ == "__main__":
    main()
