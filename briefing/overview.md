# Overview

- **Paper ID:** 2510.11693
- **Title:** Scaling Language-Centric Omnimodal Representation Learning
- **Domain:** Multimodal representation learning
- **TL;DR:** The paper shows that pretrained MLLMs already contain latent cross-modal alignment, and that LoRA contrastive tuning on language-centric pairs can activate that alignment into a strong embedding model.

## Short Summary

The paper studies why MLLM-based embedding models outperform traditional CLIP-style models on difficult multimodal tasks. It proposes LCO-EMB, which fine-tunes the MLLM language decoder with LoRA and contrastive learning on language-centric triplets, then reuses the adapted decoder inside the multimodal model. Experiments report strong MIEB-Lite, audio-text, and video-text results, plus analyses showing reduced anisotropy and a relationship between generative capability and representation quality.

## Key Results

- On MIEB-Lite, the best LCO-EMB-Omni 7B multimodal variant reports 68.8 mean multilingual score.
- On MIEB-Sub18 strategy comparisons, Qwen2.5-VL-3B with text-only LoRA reports 66.28 average versus 51.49 for the unadapted backbone.
- The paper reports that LoRA contrastive tuning outperforms full fine-tuning, projection-only tuning, and CLIP-style multimodal contrastive tuning under the studied settings.
