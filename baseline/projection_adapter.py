#!/usr/bin/env python
"""Baseline: projection-only contrastive tuning (paper Table 3, "w/ Linear Proj. (text-only)").

The backbone stays frozen; a linear layer (identity-initialised, no bias) on
top of its pooled output is trained with the same InfoNCE objective, the same
all-NLI triplets (same subset as the proposed method), batch 768, 2 epochs and
a cosine schedule.  The trained projection is then applied to the frozen
backbone's pool embeddings (text and image alike), read from the
unadapted-baseline outputs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from transformers import get_cosine_schedule_with_warmup

from method.lco_emb import POOLS, clip_texts, embed_texts, info_nce, load_backbone, load_triplets, save_array, set_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/downloads/qwen2.5-vl-3b-instruct")
    ap.add_argument("--train-triplets", default="data/downloads/all-nli/triplet/train-00000-of-00001.parquet")
    ap.add_argument("--limit-train", type=int, default=30720)
    ap.add_argument("--data-seed", type=int, default=13)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=768)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--temperature", type=float, default=0.03)
    ap.add_argument("--max-text-tokens", type=int, default=256)
    ap.add_argument("--base-dir", default="outputs/qwen2_5_vl_base")
    ap.add_argument("--output-dir", default="outputs/linear_projection_text")
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out = Path(args.output_dir)
    weights = out / "projection.pt"
    if not weights.exists():
        model, tokenizer, _ = load_backbone(args.model, device)
        model.eval()
        triplets = load_triplets(args.train_triplets, args.limit_train, args.data_seed)
        flat = clip_texts(tokenizer, [t for trip in triplets for t in trip], args.max_text_tokens)
        feats = torch.from_numpy(embed_texts(model, tokenizer, flat, device)).to(device)
        del model
        torch.cuda.empty_cache()
        anchors, positives, negatives = feats[0::3], feats[1::3], feats[2::3]

        dim = feats.shape[1]
        proj = torch.nn.Linear(dim, dim, bias=False).to(device)
        torch.nn.init.eye_(proj.weight)
        n_items, batch = anchors.shape[0], args.batch_size
        steps_per_epoch = n_items // batch
        total = steps_per_epoch * args.epochs
        optimizer = torch.optim.AdamW(proj.parameters(), lr=args.lr, weight_decay=0.0)
        scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, round(total * args.warmup_ratio)), total)
        losses = []
        for step in range(total):
            epoch, b = divmod(step, steps_per_epoch)
            perm = np.random.RandomState(args.seed * 1000 + epoch).permutation(n_items)
            idx = torch.as_tensor(perm[b * batch : (b + 1) * batch], device=device)
            a, p, n = (F.normalize(proj(x[idx]), dim=-1) for x in (anchors, positives, negatives))
            loss = info_nce(a, p, n, args.temperature)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach()))
        out.mkdir(parents=True, exist_ok=True)
        torch.save(proj.state_dict(), weights)
        (out / "train_summary.json").write_text(json.dumps({
            "updates": total, "loss_first": losses[0], "loss_last": losses[-1], "train_triplets": n_items, "args": vars(args),
        }, indent=2))
        print(f"projection trained: {total} updates, loss {losses[0]:.4f} -> {losses[-1]:.4f}", flush=True)

    state = torch.load(weights, map_location=device)
    dim = state["weight"].shape[0]
    proj = torch.nn.Linear(dim, dim, bias=False).to(device)
    proj.load_state_dict(state)
    proj.eval()
    with torch.no_grad():
        for split in args.splits:
            for pool in POOLS:
                base = np.load(Path(args.base_dir) / split / f"{pool}.npy").astype(np.float32)
                projected = F.normalize(proj(torch.from_numpy(base).to(device)), dim=-1).cpu().numpy()
                save_array(out / split / f"{pool}.npy", projected)
                print(f"{split}/{pool}: {projected.shape}", flush=True)


if __name__ == "__main__":
    main()
