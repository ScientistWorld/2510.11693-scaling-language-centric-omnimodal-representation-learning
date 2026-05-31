# Research Direction

## Research Problem

This benchmark studies whether a multimodal generative model can be converted
into a strong embedding model without discarding its existing modality
interfaces. The target behavior is improved semantic retrieval while retaining
cross-modal compatibility.

## Core Contribution

The contribution area is improving embeddings produced by a fixed multimodal
generative model. Improvements should operate on representation extraction,
training or calibration under the provided data budget, and compatibility with
the existing multimodal input pathways.

## Approach Scope

Scientists may modify pooling, sampling, optimization, normalization, and other
representation-learning choices inside the same fixed-model setting. The
multimodal input pathways should remain available so that cross-modal transfer
remains part of the problem.

## Out of Bounds

- Replacing the backbone with an embedding-specialized model such as CLIP,
  SigLIP, E5, or BGE as the main system.
- Switching to a substantially larger backbone to win through scale.
- Training on additional labeled retrieval or caption corpora not provided in
  this workspace.
- Changing the evaluation code to call the method directly or to score hidden
  implementation-specific state.
