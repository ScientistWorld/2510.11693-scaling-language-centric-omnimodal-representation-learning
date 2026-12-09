#!/usr/bin/env python
"""Minimal LCO-EMB reproduction (redteam copy of method/train_lco.py).

Identical to method/train_lco.py except three flags: --eval-seed fixes the
held-out pool independently of the training seed, --skip-base skips re-embedding
the unadapted model, and --device picks the GPU so two runs can share a job.

This implements the paper's core computation: LoRA contrastive refinement of a
generative decoder on all-NLI anchor/positive/hard-negative triplets, followed
by reusing the adapted decoder as an embedding model.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import transformers
from peft import LoraConfig, get_peft_model
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoProcessor, AutoTokenizer, get_cosine_schedule_with_warmup


class TripletDataset(Dataset):
    def __init__(self, path: Path, limit: int | None = None, seed: int = 13):
        frame = pd.read_parquet(path)
        columns = {c.lower(): c for c in frame.columns}
        self.anchor_col = columns.get("anchor") or columns.get("sentence1")
        self.pos_col = columns.get("positive") or columns.get("sentence2")
        self.neg_col = columns.get("negative") or columns.get("hard_negative")
        if not (self.anchor_col and self.pos_col and self.neg_col):
            raise ValueError(f"Cannot infer triplet columns from {list(frame.columns)}")
        if limit and len(frame) > limit:
            frame = frame.sample(limit, random_state=seed)
        self.frame = frame.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int) -> dict[str, str]:
        row = self.frame.iloc[idx]
        return {
            "anchor": str(row[self.anchor_col]),
            "positive": str(row[self.pos_col]),
            "negative": str(row[self.neg_col]),
        }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_backbone(model_path: str, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    except Exception:
        processor = None

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    loader_names = (
        "Qwen2_5_VLForConditionalGeneration",
        "AutoModelForImageTextToText",
        "AutoModelForVision2Seq",
        "AutoModelForCausalLM",
        "AutoModel",
    )
    loaders = [getattr(transformers, name) for name in loader_names if hasattr(transformers, name)]
    last_error: Exception | None = None
    for loader in loaders:
        try:
            model = loader.from_pretrained(
                model_path,
                torch_dtype=dtype,
                trust_remote_code=True,
                local_files_only=True,
            )
            model.to(device)
            return model, tokenizer, processor
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"Failed to load model from {model_path}: {last_error}")


def freeze_non_decoder(model: torch.nn.Module) -> None:
    for name, param in model.named_parameters():
        if any(key in name for key in ("visual", "vision", "projector", "multi_modal_projector", "audio")):
            param.requires_grad_(False)


def apply_lora(model: torch.nn.Module, rank: int, alpha: int, dropout: float) -> torch.nn.Module:
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    return get_peft_model(model, config)


def promote_trainable_parameters(model: torch.nn.Module) -> None:
    """Keep LoRA adapter weights in fp32 while the frozen backbone stays compact."""
    for param in model.parameters():
        if param.requires_grad and param.dtype != torch.float32:
            param.data = param.data.float()


def last_token_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    lengths = attention_mask.sum(dim=1).clamp(min=1) - 1
    return hidden[torch.arange(hidden.size(0), device=hidden.device), lengths]


def text_embeddings(model, tokenizer, texts: list[str], max_length: int) -> torch.Tensor:
    batch = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    device = next(model.parameters()).device
    batch = {k: v.to(device) for k, v in batch.items()}
    out = model(**batch, output_hidden_states=True, use_cache=False)
    hidden = out.hidden_states[-1]
    emb = last_token_pool(hidden, batch["attention_mask"])
    return F.normalize(emb.float(), dim=-1)


def info_nce_triplet(anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor, temperature: float) -> torch.Tensor:
    pos_logits = anchor @ positive.T
    neg_logits = anchor @ negative.T
    logits = torch.cat([pos_logits, neg_logits], dim=1) / temperature
    labels = torch.arange(anchor.size(0), device=anchor.device)
    return F.cross_entropy(logits, labels)


def require_finite_tensor(name: str, tensor: torch.Tensor) -> None:
    if not torch.isfinite(tensor).all():
        raise FloatingPointError(f"{name} contains non-finite values")


def require_finite_array(name: str, array: np.ndarray) -> None:
    if not np.isfinite(array).all():
        raise FloatingPointError(f"{name} contains non-finite values")


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))


def collate_triplets(rows: list[dict[str, str]]) -> dict[str, list[str]]:
    return {key: [row[key] for row in rows] for key in ("anchor", "positive", "negative")}


@torch.no_grad()
def encode_texts(model, tokenizer, texts: list[str], batch_size: int, max_length: int) -> np.ndarray:
    model.eval()
    chunks = []
    for start in range(0, len(texts), batch_size):
        emb = text_embeddings(model, tokenizer, texts[start : start + batch_size], max_length)
        chunks.append(emb.cpu().numpy())
    return np.concatenate(chunks, axis=0)


@torch.no_grad()
def try_encode_images(model, processor, image_paths: list[str], batch_size: int) -> np.ndarray | None:
    if processor is None:
        return None
    model.eval()
    chunks = []
    for start in range(0, len(image_paths), batch_size):
        images = [Image.open(path).convert("RGB") for path in image_paths[start : start + batch_size]]
        prompts = ["Describe the image."] * len(images)
        if hasattr(processor, "apply_chat_template"):
            prompts = [
                processor.apply_chat_template(
                    [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe the image."}]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for _ in images
            ]
        try:
            batch = processor(images=images, text=prompts, return_tensors="pt", padding=True)
        except Exception as exc:
            warnings.warn(f"Skipping image encoding because processor failed: {exc}")
            return None
        device = next(model.parameters()).device
        batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
        try:
            out = model(**batch, output_hidden_states=True, use_cache=False)
        except Exception as exc:
            warnings.warn(f"Skipping image encoding because model forward failed: {exc}")
            return None
        attention = batch.get("attention_mask")
        if attention is None:
            attention = torch.ones(out.hidden_states[-1].shape[:2], dtype=torch.long, device=device)
        emb = F.normalize(last_token_pool(out.hidden_states[-1], attention).float(), dim=-1)
        chunks.append(emb.cpu().numpy())
    return np.concatenate(chunks, axis=0) if chunks else None


def load_coco_eval(coco_json: Path, image_dir: Path, limit: int) -> tuple[list[str], list[str]]:
    data = json.loads(coco_json.read_text())
    by_image: dict[int, str] = {}
    for ann in data["annotations"]:
        by_image.setdefault(int(ann["image_id"]), str(ann["caption"]))
    id_to_file = {int(img["id"]): img["file_name"] for img in data["images"]}
    image_paths, captions = [], []
    for image_id, caption in by_image.items():
        path = image_dir / id_to_file[image_id]
        if path.exists():
            image_paths.append(str(path))
            captions.append(caption)
        if len(captions) >= limit:
            break
    return image_paths, captions


def retrieval_metrics(query: np.ndarray, docs: np.ndarray) -> dict[str, float]:
    sims = query @ docs.T
    ranks = np.argsort(-sims, axis=1)
    gold = np.arange(sims.shape[0])
    top1 = (ranks[:, 0] == gold).mean()
    reciprocal = np.array([1.0 / (np.where(ranks[i] == i)[0][0] + 1) for i in range(len(gold))])
    ndcg10 = np.mean([1.0 / math.log2(np.where(ranks[i, :10] == i)[0][0] + 2) if i in ranks[i, :10] else 0.0 for i in range(len(gold))])
    return {"recall_at_1": float(top1), "mrr": float(reciprocal.mean()), "ndcg_at_10": float(ndcg10)}


def anisotropy(emb: np.ndarray) -> float:
    norm = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    sim = norm @ norm.T
    n = sim.shape[0]
    return float((sim.sum() - np.trace(sim)) / (n * (n - 1)))


def save_eval_artifacts(args, model, tokenizer, processor, stage: str, out_dir: Path) -> None:
    eval_seed = args.seed + 1 if args.eval_seed < 0 else args.eval_seed
    eval_triplets = TripletDataset(Path(args.eval_triplets), limit=args.eval_limit, seed=eval_seed)
    anchors = [eval_triplets[i]["anchor"] for i in range(len(eval_triplets))]
    positives = [eval_triplets[i]["positive"] for i in range(len(eval_triplets))]
    negatives = [eval_triplets[i]["negative"] for i in range(len(eval_triplets))]
    anchor_emb = encode_texts(model, tokenizer, anchors, args.eval_batch_size, args.max_length)
    pos_emb = encode_texts(model, tokenizer, positives, args.eval_batch_size, args.max_length)
    neg_emb = encode_texts(model, tokenizer, negatives, args.eval_batch_size, args.max_length)
    require_finite_array(f"{stage}.anchor_embeddings", anchor_emb)
    require_finite_array(f"{stage}.positive_embeddings", pos_emb)
    require_finite_array(f"{stage}.negative_embeddings", neg_emb)

    stage_dir = out_dir / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(stage_dir / "text_triplet_embeddings.npz", anchor=anchor_emb, positive=pos_emb, negative=neg_emb)

    metrics = {
        "text_retrieval": retrieval_metrics(anchor_emb, pos_emb),
        "text_positive_margin": float(np.mean(np.sum(anchor_emb * pos_emb, axis=1) - np.sum(anchor_emb * neg_emb, axis=1))),
        "text_anisotropy": anisotropy(anchor_emb),
    }

    if args.coco_captions and args.coco_images:
        image_paths, captions = load_coco_eval(Path(args.coco_captions), Path(args.coco_images), args.coco_limit)
        text_emb = encode_texts(model, tokenizer, captions, args.eval_batch_size, args.max_length)
        image_emb = try_encode_images(model, processor, image_paths, args.image_batch_size)
        if image_emb is not None and image_emb.shape[1] == text_emb.shape[1]:
            require_finite_array(f"{stage}.coco_text_embeddings", text_emb)
            require_finite_array(f"{stage}.coco_image_embeddings", image_emb)
            np.savez_compressed(stage_dir / "coco_embeddings.npz", image=image_emb, text=text_emb)
            metrics["coco_image_text_retrieval"] = retrieval_metrics(text_emb, image_emb)
            metrics["image_anisotropy"] = anisotropy(image_emb)

    write_json(stage_dir / "metrics.json", metrics)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="data/downloads/qwen2.5-vl-3b-instruct")
    parser.add_argument("--train-triplets", default="data/downloads/all-nli/triplet/train-00000-of-00001.parquet")
    parser.add_argument("--eval-triplets", default="data/downloads/all-nli/triplet/dev-00000-of-00001.parquet")
    parser.add_argument("--coco-captions", default="data/downloads/coco/annotations/captions_val2017.json")
    parser.add_argument("--coco-images", default="data/downloads/coco/val2017")
    parser.add_argument("--output-dir", default="outputs/lco_emb")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--limit-train", type=int, default=4096)
    parser.add_argument("--eval-limit", type=int, default=512)
    parser.add_argument("--coco-limit", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--image-batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-skipped-updates", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--eval-seed", type=int, default=14)
    parser.add_argument("--skip-base", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    model, tokenizer, processor = load_backbone(args.model, device)
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    if not args.skip_base:
        save_eval_artifacts(args, model, tokenizer, processor, "base", out_dir)

    freeze_non_decoder(model)
    model = apply_lora(model, args.lora_r, args.lora_alpha, args.lora_dropout)
    promote_trainable_parameters(model)
    model.print_trainable_parameters()
    dataset = TripletDataset(Path(args.train_triplets), limit=args.limit_train, seed=args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_triplets)
    total_update_steps = max(1, math.ceil(len(loader) * args.epochs / args.grad_accum))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, total_update_steps // 20), total_update_steps)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses = []
    step = 0
    skipped_updates = 0
    pending_microbatches = 0
    for _epoch in range(args.epochs):
        for idx, batch in enumerate(tqdm(loader, desc="lco-emb contrastive training")):
            anchor = text_embeddings(model, tokenizer, batch["anchor"], args.max_length)
            positive = text_embeddings(model, tokenizer, batch["positive"], args.max_length)
            negative = text_embeddings(model, tokenizer, batch["negative"], args.max_length)
            require_finite_tensor("anchor embeddings", anchor)
            require_finite_tensor("positive embeddings", positive)
            require_finite_tensor("negative embeddings", negative)
            loss = info_nce_triplet(anchor, positive, negative, args.temperature) / args.grad_accum
            require_finite_tensor("contrastive loss", loss)
            loss.backward()
            losses.append(float(loss.detach().cpu()) * args.grad_accum)
            pending_microbatches += 1
            if (idx + 1) % args.grad_accum == 0:
                if args.max_grad_norm > 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm, error_if_nonfinite=False)
                    if not torch.isfinite(grad_norm):
                        optimizer.zero_grad(set_to_none=True)
                        skipped_updates += 1
                        pending_microbatches = 0
                        if skipped_updates > args.max_skipped_updates:
                            raise FloatingPointError(f"Exceeded max skipped updates due to non-finite gradients ({skipped_updates})")
                        continue
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                pending_microbatches = 0

    if pending_microbatches > 0:
        if args.max_grad_norm > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm, error_if_nonfinite=False)
            if not torch.isfinite(grad_norm):
                optimizer.zero_grad(set_to_none=True)
                skipped_updates += 1
                pending_microbatches = 0
                if skipped_updates > args.max_skipped_updates:
                    raise FloatingPointError(f"Exceeded max skipped updates due to non-finite gradients ({skipped_updates})")
        if pending_microbatches > 0:
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    write_json(
        out_dir / "train_summary.json",
        {"loss_last": losses[-1], "loss_mean": float(np.mean(losses)), "updates": step, "skipped_updates": skipped_updates, "args": vars(args)},
    )
    save_eval_artifacts(args, model, tokenizer, processor, "lco_text_lora", out_dir)


if __name__ == "__main__":
    main()
