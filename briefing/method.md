# Paper's Method

## Key Contribution

The paper proposes Language-Centric Omnimodal Embedding (LCO-EMB), which converts a pretrained multimodal generative model into an embedding model through lightweight language-centric contrastive refinement.

## Approach

The method starts from an MLLM backbone such as Qwen2.5-VL, Qwen2.5-Omni, or LLaVA-Next. For the text-only variant, it fine-tunes the language decoder with LoRA while freezing the modality encoders and projectors. Training uses all-NLI-style triplets: a premise anchor, an entailment positive, and a contradiction hard negative. The objective is InfoNCE contrastive learning over normalized embeddings, with AdamW, cosine schedule, peak learning rate `4e-4`, batch size 768, and two epochs in the paper. The paper reports LoRA rank 64 and alpha 16 for text-only variants.

After contrastive refinement, the adapted decoder is used inside the original multimodal model so the existing latent multimodal alignment can transfer the text-only embedding improvement to non-text inputs. The paper argues that LoRA is important because it minimally perturbs pretrained generative knowledge and preserves the latent cross-modal alignment.

## Main Claims

The primary claim is that language-centric contrastive refinement of an MLLM yields strong multimodal embeddings with far less multimodal paired data than CLIP-style systems.

Secondary claims are that text-only contrastive learning reduces anisotropy across modalities, improves cross-modal similarity structure, LoRA is better than full fine-tuning or projection-only adaptation for this setting, and stronger generative backbones have higher representation potential after the same contrastive refinement.
