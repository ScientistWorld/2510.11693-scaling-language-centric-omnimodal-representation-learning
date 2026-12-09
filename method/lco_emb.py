"""LCO-EMB core utilities (arXiv 2510.11693, text-only variant).

* Backbone: Qwen2.5-VL-3B-Instruct.  Only the language decoder is adapted
  (LoRA on its linear layers); the vision encoder and projector stay frozen.
* Embedding extraction follows the official LCO-Embedding code: every input is
  wrapped in the chat template with the instruction
  ``"<text>\\nSummarize the above text in one word:"`` or
  ``"<image>\\nSummarize the above image in one word:"`` plus the assistant
  generation prompt, sequences are left-padded, and the embedding is the
  final-layer hidden state at the last position, L2-normalised.
* Contrastive objective: InfoNCE of each anchor against all positives and
  hard negatives in the batch (temperature 0.03 in the official code).
"""

from __future__ import annotations

import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from PIL import Image

SYSTEM = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
TEXT_INSTRUCTION = "\nSummarize the above text in one word:"
IMAGE_INSTRUCTION = "\nSummarize the above image in one word:"
IMAGE_TOKENS = "<|vision_start|><|image_pad|><|vision_end|>"
POOLS = ("nli_queries", "nli_candidates", "coco_captions", "coco_images")


def text_prompt(text: str, style: str = "lco") -> str:
    if style == "legacy":  # earlier gym iteration: raw sentence, no template
        return text
    return f"{SYSTEM}<|im_start|>user\n{text}{TEXT_INSTRUCTION}<|im_end|>\n<|im_start|>assistant\n"


def image_prompt(style: str = "lco") -> str:
    if style == "legacy":  # earlier gym iteration: "Describe the image." prompt
        return f"{SYSTEM}<|im_start|>user\n{IMAGE_TOKENS}Describe the image.<|im_end|>\n<|im_start|>assistant\n"
    return f"{SYSTEM}<|im_start|>user\n{IMAGE_TOKENS}{IMAGE_INSTRUCTION}<|im_end|>\n<|im_start|>assistant\n"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class _NoLMHead(torch.nn.Module):
    """Embeddings only need hidden states; skip the 151k-way vocabulary projection."""

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden[..., :1]


def load_backbone(model_path: str, device: torch.device):
    from transformers import AutoProcessor, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.padding_side = "left"
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    cls = getattr(transformers, "Qwen2_5_VLForConditionalGeneration")
    model = cls.from_pretrained(model_path, torch_dtype=torch.bfloat16, local_files_only=True)
    model.lm_head = _NoLMHead()
    model.config.use_cache = False
    model.to(device)
    return model, tokenizer, processor


def decoder_linear_names(model: torch.nn.Module) -> list[str]:
    """Names of the language decoder's attention/MLP projections (never the vision tower)."""
    pattern = re.compile(r"layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$")
    names = [
        name
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and "visual" not in name and pattern.search(name)
    ]
    if not names:
        raise RuntimeError("no decoder linear layers found for LoRA")
    return names


def attach_lora(model: torch.nn.Module, rank: int, alpha: int, dropout: float):
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, bias="none", target_modules=decoder_linear_names(model))
    peft_model = get_peft_model(model, config)
    for param in peft_model.parameters():
        if param.requires_grad and param.dtype != torch.float32:
            param.data = param.data.float()
    return peft_model


def load_adapted(model_path: str, adapter: str | None, device: torch.device):
    model, tokenizer, processor = load_backbone(model_path, device)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
        model.to(device)
    model.eval()
    return model, tokenizer, processor


def last_hidden(model, batch: dict) -> torch.Tensor:
    out = model(**batch, output_hidden_states=True, use_cache=False, return_dict=True)
    return F.normalize(out.hidden_states[-1][:, -1, :].float(), dim=-1)


def clip_texts(tokenizer, texts: list[str], max_tokens: int) -> list[str]:
    """Cap very long inputs so the instruction suffix is never truncated away."""
    ids = tokenizer(list(texts), add_special_tokens=False)["input_ids"]
    return [t if len(i) <= max_tokens else tokenizer.decode(i[:max_tokens]) for t, i in zip(texts, ids)]


def embed_text_batch(model, tokenizer, texts: list[str], device, style: str = "lco") -> torch.Tensor:
    batch = tokenizer([text_prompt(t, style) for t in texts], padding=True, return_tensors="pt")
    batch = {k: v.to(device) for k, v in batch.items()}
    return last_hidden(model, batch)


@torch.no_grad()
def embed_texts(model, tokenizer, texts: list[str], device, batch_size: int = 128, max_tokens: int = 256, style: str = "lco") -> np.ndarray:
    texts = clip_texts(tokenizer, texts, max_tokens)
    order = np.argsort([len(t) for t in texts], kind="stable")
    chunks = []
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        emb = embed_text_batch(model, tokenizer, [texts[i] for i in idx], device, style)
        chunks.append((idx, emb.cpu().numpy()))
    dim = chunks[0][1].shape[1]
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for idx, emb in chunks:
        out[idx] = emb
    return out


def load_image(path: str, style: str = "lco") -> Image.Image:
    image = Image.open(path).convert("RGB")
    if style == "lco":
        image.thumbnail((700, 700))  # as in the official LCO-Embedding code
    return image


@torch.no_grad()
def embed_images(model, processor, paths: list[str], device, batch_size: int = 16, style: str = "lco", log_every: int = 50) -> np.ndarray:
    prompt = image_prompt(style)

    def prepare(start: int):
        images = [load_image(p, style) for p in paths[start : start + batch_size]]
        return processor(images=images, text=[prompt] * len(images), padding=True, return_tensors="pt")

    starts = list(range(0, len(paths), batch_size))
    chunks = []
    depth = 3
    with ThreadPoolExecutor(max_workers=depth) as pool:
        pending = [pool.submit(prepare, s) for s in starts[:depth]]
        for i, start in enumerate(starts):
            batch = pending.pop(0).result()
            if i + depth < len(starts):
                pending.append(pool.submit(prepare, starts[i + depth]))
            batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
            chunks.append(last_hidden(model, batch).cpu().numpy())
            if log_every and (i + 1) % log_every == 0:
                print(f"  images {min(start + batch_size, len(paths))}/{len(paths)}", flush=True)
    return np.concatenate(chunks, axis=0)


def read_pool(pool_dir: Path, pool: str) -> list[str]:
    field = "image" if pool == "coco_images" else "text"
    with open(pool_dir / f"{pool}.jsonl", encoding="utf-8") as fh:
        return [json.loads(line)[field] for line in fh if line.strip()]


def save_array(path: Path, array: np.ndarray, dtype=np.float16) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not np.isfinite(array).all():
        raise FloatingPointError(f"non-finite embeddings for {path}")
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, array.astype(dtype))
    tmp.replace(path)


def info_nce(anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor, temperature: float) -> torch.Tensor:
    logits = anchor @ torch.cat([positive, negative], dim=0).T / temperature
    labels = torch.arange(anchor.size(0), device=anchor.device)
    return F.cross_entropy(logits, labels)


def load_triplets(path: str, limit: int, data_seed: int) -> list[tuple[str, str, str]]:
    """First ``limit`` rows of a fixed shuffle, so smaller subsets nest in larger ones."""
    import pandas as pd

    frame = pd.read_parquet(path)
    cols = {c.lower(): c for c in frame.columns}
    rows = list(zip(frame[cols["anchor"]].astype(str), frame[cols["positive"]].astype(str), frame[cols["negative"]].astype(str)))
    order = np.random.RandomState(data_seed).permutation(len(rows))
    return [rows[i] for i in order[:limit]]
