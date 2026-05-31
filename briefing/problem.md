# Problem Definition

## Research Question

How can a multimodal generative model be converted into a strong general-purpose embedding model for text, image-text, and other multimodal retrieval-style tasks while preserving its pretrained multimodal knowledge?

## Why It Matters

Multimodal embeddings are used for retrieval, classification by similarity,
visual document search, and semantic comparison. Existing embedding systems
often require very large paired multimodal datasets, but many important tasks
need deeper multimodal and multilingual understanding than standard
image-text pretraining provides.

## Success Criteria

A successful system should produce embeddings that rank semantically matched
items ahead of mismatched items, work across modality boundaries, and avoid
collapsing representations into an anisotropic space. Improvements should be
measured against the unmodified reference system and standard embedding
baselines under fixed model and data budgets.
