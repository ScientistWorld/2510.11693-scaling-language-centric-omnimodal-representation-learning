# Paper's Method

## Key Contribution

The paper proposes Language-Centric Omnimodal Embedding (LCO-EMB). It turns a
pretrained multimodal generative model into an embedding model through a light
contrastive refinement that uses language data only. Its premise is that the
MLLM's generative pretraining already aligns modalities in a shared latent
space. Contrastive learning on text then sharpens that space for every modality
at once.

## Approach (as implemented in `method/`)

- **Backbone:** Qwen2.5-VL-3B-Instruct. The vision encoder and merger are frozen.
- **Embedding extraction:**
  - prompt the model to "Summarize the above text in one word:" (or
    "...image in one word:"), using the official chat template with left
    padding;
  - take the final hidden state of the last token and L2-normalise it.
  - Images are thumbnailed to fit 700×700.
- **Adaptation:**
  - LoRA with rank 64, alpha 16, dropout 0.05 on every language-decoder
    linear layer (q/k/v/o, gate/up/down), 252 modules.
- **Objective:** InfoNCE with temperature 0.03. Each anchor is contrasted
  against every positive and every hard negative in the batch.
- **Data:** all-NLI triplets (premise, entailed, contradicting). The paper
  uses about 276k triplets. The gym reference uses a fixed 30,720-triplet
  subset.
- **Optimisation:**
  - AdamW at learning rate 4e-4, cosine schedule with 5% warmup, gradient
    clipping 1.0, 2 epochs;
  - **batch 768**, kept exact with GradCache (the gradient is computed with
    respect to the embeddings first, then the encoder is re-run chunk by
    chunk with gradient checkpointing).
- **Inference:** the trained adapter is merged into the decoder and reused
  unchanged for both text and image inputs.

## Main Claims

1. Text-only contrastive refinement of an MLLM gives strong multimodal
   embeddings, using far less paired multimodal data than CLIP-style
   training. In the gym, image-text retrieval rises well above the base model
   even though no images are seen in training.
2. Text-only refinement reduces anisotropy in every modality.
3. LoRA beats projection-only adaptation and full fine-tuning.
4. Averaging the weights of several adapted models ("model soup") helps.
5. Stronger generative backbones have more representation potential.
