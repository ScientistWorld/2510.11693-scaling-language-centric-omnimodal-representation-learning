#!/usr/bin/env python
"""Train LCO-EMB (text-only variant) on all-NLI triplets.

Language-centric contrastive refinement (paper Sec. 3-4.1): LoRA (r=64,
alpha=16) on the language decoder of Qwen2.5-VL-3B-Instruct; vision encoder
and projector frozen; InfoNCE of every anchor against all positives and
contradiction hard negatives in a batch of 768 triplets; AdamW, peak LR 4e-4,
cosine schedule, 2 epochs.  Only the amount of training data is scaled down
(``--limit-train``).

The 768-triplet contrastive batch (2304 sequences) is computed exactly with
gradient caching: embed the whole batch without gradients, take the gradient
of the loss w.r.t. the embeddings, then re-embed chunk by chunk with gradients
(same dropout masks) and back-propagate the cached embedding gradients.  This
gives the same gradient as one 768-triplet forward/backward with a fraction of
the memory.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from transformers import get_cosine_schedule_with_warmup

from method.lco_emb import attach_lora, clip_texts, embed_text_batch, info_nce, load_backbone, load_triplets, set_seed

TEMPLATE_TOKENS = 32  # chat template + instruction around each text


def token_chunks(order: np.ndarray, lengths: np.ndarray, budget: int, max_items: int) -> list[np.ndarray]:
    """Split length-sorted items into chunks whose padded token count stays under ``budget``."""
    chunks, current, longest = [], [], 0
    for i in order:
        longest_new = max(longest, int(lengths[i]))
        if current and (longest_new * (len(current) + 1) > budget or len(current) >= max_items):
            chunks.append(np.asarray(current))
            current, longest_new = [], int(lengths[i])
        current.append(int(i))
        longest = longest_new
    if current:
        chunks.append(np.asarray(current))
    return chunks


def grad_cache_step(model, tokenizer, texts, lengths, batch, args, device):
    order = np.argsort(lengths, kind="stable")
    chunks = token_chunks(order, lengths, args.chunk_tokens, args.chunk_size)
    reps = None
    states = []
    with torch.no_grad():
        for idx in chunks:
            states.append(torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.get_rng_state())
            emb = embed_text_batch(model, tokenizer, [texts[i] for i in idx], device)
            if reps is None:
                reps = torch.empty(len(texts), emb.shape[1], device=device, dtype=torch.float32)
            reps[torch.as_tensor(idx, device=device)] = emb
    reps.requires_grad_(True)
    loss = info_nce(reps[:batch], reps[batch : 2 * batch], reps[2 * batch :], args.temperature)
    if not torch.isfinite(loss):
        return float(loss.detach()), False
    loss.backward()
    grads = reps.grad.detach()
    for idx, state in zip(chunks, states):
        if device.type == "cuda":
            torch.cuda.set_rng_state(state, device)
        else:
            torch.set_rng_state(state)
        emb = embed_text_batch(model, tokenizer, [texts[i] for i in idx], device)
        emb.backward(gradient=grads[torch.as_tensor(idx, device=device)])
    return float(loss.detach()), True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/downloads/qwen2.5-vl-3b-instruct")
    ap.add_argument("--train-triplets", default="data/downloads/all-nli/triplet/train-00000-of-00001.parquet")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--limit-train", type=int, default=30720)
    ap.add_argument("--data-seed", type=int, default=13, help="selects the training subset (subsets nest)")
    ap.add_argument("--seed", type=int, default=13, help="LoRA init, batch order and dropout")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=768)
    ap.add_argument("--chunk-size", type=int, default=256, help="max sequences per gradient-cache chunk")
    ap.add_argument("--chunk-tokens", type=int, default=16384, help="max padded tokens per chunk")
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--temperature", type=float, default=0.03)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--max-text-tokens", type=int, default=256)
    ap.add_argument("--max-skipped", type=int, default=3)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (smoke tests only)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out = Path(args.output_dir)
    if (out / "adapter" / "adapter_config.json").exists() and (out / "train_summary.json").exists():
        print(f"adapter already trained in {out}; skipping")
        return
    out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    model, tokenizer, _ = load_backbone(args.model, device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = attach_lora(model, args.lora_r, args.lora_alpha, args.lora_dropout)
    model.print_trainable_parameters()

    triplets = load_triplets(args.train_triplets, args.limit_train, args.data_seed)
    flat = clip_texts(tokenizer, [t for trip in triplets for t in trip], args.max_text_tokens)
    flat_len = np.asarray([len(ids) + TEMPLATE_TOKENS for ids in tokenizer(flat, add_special_tokens=False)["input_ids"]])
    anchors, positives, negatives = flat[0::3], flat[1::3], flat[2::3]
    a_len, p_len, n_len = flat_len[0::3], flat_len[1::3], flat_len[2::3]
    n_items, batch = len(anchors), args.batch_size
    steps_per_epoch = n_items // batch
    if steps_per_epoch < 1:
        raise ValueError(f"{n_items} triplets cannot fill one batch of {batch}")
    total = steps_per_epoch * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, round(total * args.warmup_ratio)), total)

    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    ckpt_path = out / "ckpt.pt"
    step, skipped, losses = 0, 0, []
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        set_peft_model_state_dict(model, ckpt["lora"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        step, skipped, losses = ckpt["step"], ckpt["skipped"], ckpt["losses"]
        print(f"resumed from step {step}")

    model.train()
    start_time = time.time()
    start_step = step
    while step < total:
        epoch, b = divmod(step, steps_per_epoch)
        perm = np.random.RandomState(args.seed * 1000 + epoch).permutation(n_items)
        idx = perm[b * batch : (b + 1) * batch]
        texts = [anchors[i] for i in idx] + [positives[i] for i in idx] + [negatives[i] for i in idx]
        lengths = np.concatenate([a_len[idx], p_len[idx], n_len[idx]])
        optimizer.zero_grad(set_to_none=True)
        loss, ok = grad_cache_step(model, tokenizer, texts, lengths, batch, args, device)
        grad_norm = float("nan")
        if ok:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm))
            ok = math.isfinite(grad_norm)
        if ok:
            optimizer.step()
        else:
            skipped += 1
            optimizer.zero_grad(set_to_none=True)
            if skipped > args.max_skipped:
                raise FloatingPointError(f"too many non-finite updates ({skipped})")
        scheduler.step()
        step += 1
        losses.append(loss)
        elapsed = time.time() - start_time
        rate = (step - start_step) * batch / max(elapsed, 1e-6)
        mem = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
        print(
            f"step {step}/{total} epoch {epoch} loss {loss:.4f} grad_norm {grad_norm:.3f} "
            f"lr {scheduler.get_last_lr()[0]:.2e} triplets/s {rate:.1f} peak_mem {mem:.1f}GB",
            flush=True,
        )
        if step % args.save_every == 0 and step < total:
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save(
                {"lora": get_peft_model_state_dict(model), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "step": step, "skipped": skipped, "losses": losses},
                tmp,
            )
            tmp.replace(ckpt_path)

    model.save_pretrained(out / "adapter")
    summary = {
        "updates": step,
        "skipped_updates": skipped,
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "loss_mean_last_epoch": float(np.mean(losses[-steps_per_epoch:])) if losses else None,
        "train_triplets": n_items,
        "train_seconds_this_session": time.time() - start_time,
        "args": vars(args),
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2))
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(json.dumps({k: v for k, v in summary.items() if k != "args"}))


if __name__ == "__main__":
    main()
