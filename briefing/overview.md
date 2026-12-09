# Overview

- **Paper ID:** 2510.11693
- **Title:** Scaling Language-Centric Omnimodal Representation Learning
- **Domain:** Multimodal representation learning
- **TL;DR:** Pretrained MLLMs already contain latent cross-modal alignment.
  LoRA contrastive tuning on language-only pairs activates it into a strong
  embedding model for every modality.

## Short Summary

The paper asks why MLLM-based embedding models beat CLIP-style models on hard
multimodal tasks. It proposes LCO-EMB:
- fine-tune the MLLM language decoder with LoRA and a contrastive loss on
  language-centric triplets;
- reuse the adapted decoder inside the multimodal model.

It reports strong MIEB-Lite, audio-text and video-text results. Its analyses
show lower anisotropy, and a link between generative capability and
representation quality.

## Key Results (paper)

- MIEB-Lite: the best LCO-EMB-Omni 7B variant reports a mean of 68.8.
- MIEB-Sub18 strategy comparison, Qwen2.5-VL-3B: text-only LoRA scores 66.28
  on average, against 51.49 for the unadapted backbone and lower scores for
  projection-only tuning and full fine-tuning.

## This Gym

MIEB is not packaged. The gym is a scaled-down version with:
- the paper's backbone (Qwen2.5-VL-3B);
- the paper's training recipe, on 30,720 of the paper's all-NLI triplets;
- two scored retrieval experiments: held-out all-NLI text retrieval, and
  COCO val2017 5k image-text retrieval as the transfer test.

The paper's direction holds at this scale:

| | text R@1 | t2i R@1 |
|---|---|---|
| unadapted base | 0.551 | 0.255 |
| projection-only | 0.608 | 0.329 |
| LCO-EMB reference | 0.726 | 0.458 |
