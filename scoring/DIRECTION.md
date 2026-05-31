# Research Direction

## Research Problem

This benchmark studies whether a multimodal generative model can be converted
into a strong embedding model without discarding its existing modality
interfaces. The target behavior is improved semantic retrieval while retaining
cross-modal compatibility.

## Core Contribution

The contribution area is language-centric adaptation of a generative decoder
for embedding use. Improvements should operate on how the existing decoder is
adapted, regularized, pooled, or trained for representation learning while
keeping the multimodal backbone family intact.

## Approach Scope

Scientists may modify adapter placement, pooling, contrastive sampling,
optimization, normalization, and other representation-learning choices inside
the same adaptation setting. The frozen multimodal input pathways should remain
available so that cross-modal transfer remains part of the problem.

## Out of Bounds

- Replacing the backbone with an embedding-specialized model such as CLIP,
  SigLIP, E5, or BGE as the main system.
- Switching to a substantially larger backbone to win through scale.
- Training on additional labeled retrieval or caption corpora not provided in
  this workspace.
- Changing the evaluation code to call the method directly or to score hidden
  implementation-specific state.
