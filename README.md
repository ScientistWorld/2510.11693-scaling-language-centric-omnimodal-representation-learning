# Scaling Language-Centric Omnimodal Representation Learning

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2510.11693"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2510.11693-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2510.11693](https://arxiv.org/abs/2510.11693) |
|:---|:---|
| **Domain** | Multimodal representation learning |
| **TL;DR** | The paper shows that pretrained MLLMs already contain latent cross-modal alignment, and that LoRA contrastive tuning on language-centric pairs can activate that alignment into a strong embedding model. |

## Summary

The paper studies why MLLM-based embedding models outperform traditional CLIP-style models on difficult multimodal tasks. It proposes LCO-EMB, which fine-tunes the MLLM language decoder with LoRA and contrastive learning on language-centric triplets, then reuses the adapted decoder inside the multimodal model. Experiments report strong MIEB-Lite, audio-text, and video-text results, plus analyses showing reduced anisotropy and a relationship between generative capability and representation quality.

## Problem

How can a multimodal generative model be converted into a strong general-purpose embedding model for text, image-text, and other multimodal retrieval-style tasks while preserving its pretrained multimodal knowledge?

## The paper's method

The paper proposes Language-Centric Omnimodal Embedding (LCO-EMB), which converts a pretrained multimodal generative model into an embedding model through lightweight language-centric contrastive refinement.

## Key results of the paper

- On MIEB-Lite, the best LCO-EMB-Omni 7B multimodal variant reports 68.8 mean multilingual score.
- On MIEB-Sub18 strategy comparisons, Qwen2.5-VL-3B with text-only LoRA reports 66.28 average versus 51.49 for the unadapted backbone.
- The paper reports that LoRA contrastive tuning outperforms full fine-tuning, projection-only tuning, and CLIP-style multimodal contrastive tuning under the studied settings.

## Run it

```bash
pip install sciworld
sw research 2510.11693 --mode innovate --agent claude-code
sw evaluate 2510.11693
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

