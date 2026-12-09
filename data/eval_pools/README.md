# Evaluation pools

Each split (`train` = visible, `test` = held out) has four manifests. Each has
one JSON object per line:

| file | line format | train rows | test rows |
|---|---|---|---|
| `nli_queries.jsonl` | `{"text": ...}` (all-NLI premise) | 5,882 | 5,923 |
| `nli_candidates.jsonl` | `{"text": ...}` (all-NLI hypothesis) | 12,315 | 12,378 |
| `coco_captions.jsonl` | `{"text": ...}` (COCO caption) | 25,000 | 25,000 |
| `coco_images.jsonl` | `{"image": "data/downloads/coco/..."}` | 5,000 | 5,000 |

Sources:
- train: all-NLI *dev* split; 5,000 COCO train2017 images (fetched one by one
  by `scripts/download.sh`) with their first five captions;
- test: all-NLI *test* split; COCO val2017, 5,000 images with five captions
  each.

The rows are shuffled independently. Which rows belong together is stored only
in `eval/<split>/answer_key.json`. The pools are built by
`eval/<split>/build_pool.py` from the raw annotation files.

## Artifact contract

A method writes `outputs/<method>/<split>/<pool>.npy` for each of the four
pools:
- a 2-D float array with exactly one row per manifest line, in manifest order;
- width at most 4096, and the same width within each experiment;
- finite values, and no all-zero row.

Each row must depend only on its own item. See `scoring/CONSTRAINTS.md`. The
evaluator L2-normalises rows and ranks by cosine similarity. A missing or
invalid pool makes that split's run fail, scoring 0.0 on every metric.
