#!/usr/bin/env python
"""Projection-only contrastive baseline from the LCO-EMB ablation.

The paper compares LoRA decoder adaptation against a shallow projection layer
trained after the frozen model output. This baseline keeps the Qwen2.5-VL
backbone frozen and trains only a linear map on the same all-NLI triplets.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from method.train_lco import (
    TripletDataset,
    anisotropy,
    collate_triplets,
    encode_texts,
    info_nce_triplet,
    load_backbone,
    load_coco_eval,
    require_finite_array,
    set_seed,
    text_embeddings,
    try_encode_images,
    write_json,
)


class LinearProjection(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.proj = torch.nn.Linear(dim, dim, bias=False)
        torch.nn.init.eye_(self.proj.weight)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(embeddings.float()), dim=-1)


@torch.no_grad()
def infer_embedding_dim(model, tokenizer, max_length: int) -> int:
    sample = text_embeddings(model, tokenizer, ["dimension probe"], max_length)
    return int(sample.shape[-1])


@torch.no_grad()
def frozen_text_embeddings(model, tokenizer, texts: list[str], max_length: int) -> torch.Tensor:
    return text_embeddings(model, tokenizer, texts, max_length).detach()


@torch.no_grad()
def encode_projected_texts(model, tokenizer, projection, texts: list[str], batch_size: int, max_length: int) -> np.ndarray:
    chunks = []
    for start in range(0, len(texts), batch_size):
        base = text_embeddings(model, tokenizer, texts[start : start + batch_size], max_length)
        chunks.append(projection(base).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def retrieval_metrics(query: np.ndarray, docs: np.ndarray) -> dict[str, float]:
    sims = query @ docs.T
    ranks = np.argsort(-sims, axis=1)
    gold = np.arange(sims.shape[0])
    top1 = (ranks[:, 0] == gold).mean()
    reciprocal = np.array([1.0 / (np.where(ranks[i] == i)[0][0] + 1) for i in range(len(gold))])
    ndcg10 = np.mean([1.0 / math.log2(np.where(ranks[i, :10] == i)[0][0] + 2) if i in ranks[i, :10] else 0.0 for i in range(len(gold))])
    return {"recall_at_1": float(top1), "mrr": float(reciprocal.mean()), "ndcg_at_10": float(ndcg10)}


def save_projected_artifacts(args, model, tokenizer, processor, projection, out_dir: Path) -> None:
    eval_triplets = TripletDataset(Path(args.eval_triplets), limit=args.eval_limit, seed=args.seed + 1)
    anchors = [eval_triplets[i]["anchor"] for i in range(len(eval_triplets))]
    positives = [eval_triplets[i]["positive"] for i in range(len(eval_triplets))]
    negatives = [eval_triplets[i]["negative"] for i in range(len(eval_triplets))]
    anchor_emb = encode_projected_texts(model, tokenizer, projection, anchors, args.eval_batch_size, args.max_length)
    pos_emb = encode_projected_texts(model, tokenizer, projection, positives, args.eval_batch_size, args.max_length)
    neg_emb = encode_projected_texts(model, tokenizer, projection, negatives, args.eval_batch_size, args.max_length)
    require_finite_array("projection.anchor_embeddings", anchor_emb)
    require_finite_array("projection.positive_embeddings", pos_emb)
    require_finite_array("projection.negative_embeddings", neg_emb)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "text_triplet_embeddings.npz", anchor=anchor_emb, positive=pos_emb, negative=neg_emb)
    metrics = {
        "text_retrieval": retrieval_metrics(anchor_emb, pos_emb),
        "text_positive_margin": float(np.mean(np.sum(anchor_emb * pos_emb, axis=1) - np.sum(anchor_emb * neg_emb, axis=1))),
        "text_anisotropy": anisotropy(anchor_emb),
    }

    if args.coco_captions and args.coco_images:
        image_paths, captions = load_coco_eval(Path(args.coco_captions), Path(args.coco_images), args.coco_limit)
        text_emb = encode_projected_texts(model, tokenizer, projection, captions, args.eval_batch_size, args.max_length)
        image_emb = try_encode_images(model, processor, image_paths, args.image_batch_size)
        if image_emb is not None and image_emb.shape[1] == text_emb.shape[1]:
            with torch.no_grad():
                device = next(projection.parameters()).device
                image_emb = projection(torch.from_numpy(image_emb).to(device)).cpu().numpy()
            require_finite_array("projection.coco_text_embeddings", text_emb)
            require_finite_array("projection.coco_image_embeddings", image_emb)
            np.savez_compressed(out_dir / "coco_embeddings.npz", image=image_emb, text=text_emb)
            metrics["coco_image_text_retrieval"] = retrieval_metrics(text_emb, image_emb)
            metrics["image_anisotropy"] = anisotropy(image_emb)

    write_json(out_dir / "metrics.json", metrics)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="data/downloads/qwen2.5-vl-3b-instruct")
    parser.add_argument("--train-triplets", default="data/downloads/all-nli/triplet/train-00000-of-00001.parquet")
    parser.add_argument("--eval-triplets", default="data/downloads/all-nli/triplet/dev-00000-of-00001.parquet")
    parser.add_argument("--coco-captions", default="data/downloads/coco/annotations/captions_val2017.json")
    parser.add_argument("--coco-images", default="data/downloads/coco/val2017")
    parser.add_argument("--output-dir", default="outputs/projection_text_projection")
    parser.add_argument("--limit-train", type=int, default=4096)
    parser.add_argument("--eval-limit", type=int, default=512)
    parser.add_argument("--coco-limit", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--image-batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, processor = load_backbone(args.model, device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    projection = LinearProjection(infer_embedding_dim(model, tokenizer, args.max_length)).to(device)
    optimizer = torch.optim.AdamW(projection.parameters(), lr=args.lr)
    dataset = TripletDataset(Path(args.train_triplets), limit=args.limit_train, seed=args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_triplets)

    losses = []
    projection.train()
    for _epoch in range(args.epochs):
        for batch in tqdm(loader, desc="projection contrastive training"):
            with torch.no_grad():
                anchor = frozen_text_embeddings(model, tokenizer, batch["anchor"], args.max_length)
                positive = frozen_text_embeddings(model, tokenizer, batch["positive"], args.max_length)
                negative = frozen_text_embeddings(model, tokenizer, batch["negative"], args.max_length)
            loss = info_nce_triplet(projection(anchor), projection(positive), projection(negative), args.temperature)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"projection loss is not finite: {loss}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(projection.state_dict(), out_dir / "projection.pt")
    write_json(out_dir / "train_summary.json", {"loss_last": losses[-1], "loss_mean": float(np.mean(losses)), "args": vars(args)})
    projection.eval()
    save_projected_artifacts(args, model, tokenizer, processor, projection, out_dir / "linear_projection_text")


if __name__ == "__main__":
    main()
