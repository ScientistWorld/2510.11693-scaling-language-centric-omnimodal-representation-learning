# Research Direction

## Research Problem

Turn a fixed multimodal generative model into a strong embedding model with
language-only training data, so that the gain shows up in text retrieval and
also carries over to image-text retrieval.

## Core Contribution Sought

Better embeddings from the fixed backbone under the language-only data rule.
Progress means higher held-out scores in both experiments. Image-text
retrieval carries the larger weight, because cross-modal transfer is the point
of the problem.

## Approach Scope

In scope: anything that changes how the backbone is adapted or how embeddings
are extracted. Examples:
- adaptation method and capacity;
- loss and negatives;
- data selection and use of the allowed triplets;
- optimisation and schedules;
- prompts and pooling;
- merging or averaging your own trained models;
- fixed post-hoc transforms estimated on training data.

## Out of Bounds

- Replacing the backbone, or adding another pretrained encoder (CLIP, SigLIP,
  E5, BGE, ...) to the system.
- Training or calibrating on image-caption pairs, the all-NLI dev/test splits,
  or the public pairings of evaluation items.
- Embeddings that depend on other items of an evaluation pool: pool-statistic
  normalisation, re-ranking, cross-scoring, row copying.
- Editing `eval/`, the evaluation manifests or the answer keys.
