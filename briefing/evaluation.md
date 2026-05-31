# Evaluation

## Metrics

Retrieval tasks are measured with Recall@1, MRR, and nDCG@10 depending on the task format. Semantic-similarity tasks use correlation between embedding similarity and human similarity labels. Linear probing and zero-shot classification use accuracy, document retrieval uses nDCG@5, and clustering uses NMI.

Representation collapse is tracked with anisotropy: the mean pairwise cosine similarity among embeddings from random examples. Lower anisotropy indicates a more dispersed representation space and is an important constraint metric because a useful embedding model should improve retrieval without merely collapsing all inputs together.

## Baselines and Targets

The primary baseline is the unmodified pretrained multimodal model used as an
embedding system. Paper-reported comparison targets include MIEB-Lite and
MIEB-Sub18 category averages from Tables 1 and 3.

## Evaluation Protocol

For this reproduction, each candidate system writes embedding artifacts for
held-out all-NLI triplets and a COCO image-text subset. The evaluator reads
only those artifacts and computes retrieval and anisotropy metrics. This
scaled protocol tests whether a candidate improves similarity matching and
representation geometry while preserving image-text transfer under the same
model and data budget.
