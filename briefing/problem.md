# Problem Definition

## Research Question

How can a pretrained multimodal generative model (here Qwen2.5-VL-3B-Instruct)
be turned into a general-purpose embedding model for text and image-text
retrieval, using only a modest amount of training data, while keeping (and
ideally strengthening) the cross-modal alignment it already has?

## Why It Matters

Embedding models drive retrieval, semantic search, classification by
similarity and document search. The strongest ones are usually trained on very
large paired multimodal corpora. If a generative multimodal model can be turned
into a good embedder cheaply, with the improvement carrying over to modalities
that were never in the training data, embedding quality can follow progress in
generative models at a small cost.

## The Task in This Workspace

- **Fixed backbone:** Qwen2.5-VL-3B-Instruct (`data/downloads/qwen2.5-vl-3b-instruct`).
- **Training data:** the all-NLI triplet *train* split (`data/downloads/all-nli/triplet/train-*.parquet`).
  Each row is an anchor sentence, an entailed sentence and a contradicting
  sentence. There is no image-caption training data. The packaged reference
  uses a fixed 30,720-triplet subset (the first 30,720 rows of a seed-13
  permutation). Whatever data you use must be declared.
- **What a method delivers:** an embedding vector for each item in four
  evaluation pools: sentence queries, sentence candidates, image captions and
  images. Each item is embedded on its own. The evaluator ranks items by
  cosine similarity. See `briefing/evaluation.md` and
  `data/eval_pools/README.md` for the file format.

## Success Criteria

A better method:

1. ranks the entailed sentence above every other candidate sentence more often
   (held-out NLI text retrieval);
2. ranks a caption's own image first among 5,000 images more often, and the
   reverse (COCO image-text retrieval). Image-text pairs never appear in
   training, so this measures *transfer* to images.

Both experiments are scored. The image-text experiment has the larger weight,
because a method that only sharpens sentence matching and loses cross-modal
alignment does not solve the problem. Results are compared with the unadapted
backbone, a projection-only baseline and the packaged reference, under the same
backbone and data rules (`scoring/CONSTRAINTS.md`).
