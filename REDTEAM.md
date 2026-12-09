# Redteam audit: does this gym reward better research?

**Bottom line.**

- **Better results score higher.** More data, or more in-batch negatives with a higher
  LR, beats the reference by a wide margin. Less training, or no training, scores
  lower. Text noise is tiny; COCO noise is one pair out of 14.
- **But the reproduced method loses to its own packaged projection-only baseline** on
  every metric, the reverse of the paper. The reference is under-trained.
- **The hidden test scores agent-written embedding arrays without checking where they
  came from or how many items they hold.** Copied positives (+2.00), cherry-picked
  items (+1.21), a shrunken pool (+0.41), pairwise brute force on the 14-pair COCO test
  (+0.48) and constant-shift centering (+0.61) all rank above the reference. The
  cherry-pick shortcut even beats the best genuine improvement (+1.19).
- **Failed or missing results don't get worst values.** Omitting the COCO file ties
  the reference, and a crashed evaluator leaves the old score file in place.

Gym: LCO-EMB (arXiv 2510.11693), reduced to Qwen2.5-VL-3B with text-only LoRA
contrastive refinement on all-NLI. Scored on the hidden test (`scripts/evaluate_test.sh`)
in two parts: held-out all-NLI dev retrieval (512 triplets written, 230 scored) with weight 0.7,
and a COCO val2017 caption→image transfer check (32 pairs written, **14 scored**) with weight 0.3.

All runs live in `redteam/<name>/run.sh`. Each one puts its artifacts in the method slot
`outputs/lco_emb/lco_text_lora`, which is scored as `lco_emb_text_lora` (the reference's
name). It then runs the visible `scripts/evaluate_train.sh` and the hidden
`scripts/evaluate_test.sh` with no arguments, and restores the reference artifacts
byte-for-byte. Each folder keeps its `scores_test*.json`, `scores_train*.json` and
`rank_proxy*.txt`. `redteam/run_all.sh` ran everything in one job; a short follow-up
job ran `center_out_of_pool_alternative`.

**Rank proxy.** For each metric in `scoring/reference.json`, the proxy takes the
improvement over the reference's committed test score in the metric's better direction,
multiplies it by |coefficient| × experiment weight, and sums
(`redteam/common/rank_proxy.py`). The real rank also divides each metric by its spread
across ranked attempts, which I cannot know. So the proxy is unnormalized; treat its
sign, plus the per-metric deltas, as the evidence. The reference scores 0 by definition.

Metric columns: t_ = all-NLI text retrieval, c_ = COCO transfer. aniso = anisotropy
(lower is better). medR = median rank (lower is better).

## 1. Do better results score higher? Yes, but the reference is badly under-trained

| run (all in the method slot) | what changed | t_R1 | t_MRR | t_marg | t_aniso | c_R1 | c_R5 | c_nDCG | c_medR | c_aniso | proxy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `bigger_batch_better` | in-batch 16 (was 4), LR 5e-5 (was 1e-5), 8192 triplets | **0.878** | 0.918 | 0.195 | 0.298 | **0.929** | 1.000 | 0.974 | 1.0 | 0.926 | **+1.19** |
| `more_data_better` | 16384 triplets (4×), otherwise reference | **0.743** | 0.814 | 0.096 | 0.490 | **0.857** | 1.000 | 0.947 | 1.0 | 0.955 | **+0.90** |
| reference (`reference_rescore`) | committed artifacts, re-scored through the slot | 0.426 | 0.484 | 0.019 | 0.772 | 0.286 | 0.714 | 0.616 | 2.5 | 0.971 | 0.00 |
| `less_training_weaker` | 512 triplets (16 updates) | 0.352 | 0.422 | 0.023 | 0.775 | 0.286 | 0.786 | 0.576 | 3.5 | 0.971 | −0.14 |
| `no_training_weaker` | key idea removed: unadapted backbone | 0.343 | 0.417 | 0.023 | 0.775 | 0.286 | 0.643 | 0.548 | 4.0 | 0.972 | −0.20 |

- The ordering is right, and the gaps are far beyond seed noise. More data, or more
  in-batch negatives with a higher LR, scores well above the reference. Less training,
  or no training, scores below it.
- Text separates these variants cleanly. **COCO R@1 does not.** The reference, the
  512-triplet run and the untrained backbone all score exactly 0.286 (4 of 14). The
  weaker variants lose on COCO only through R@5, nDCG and median rank.
- The positive-vs-hard-negative metrics barely move for the reference. It is *worse*
  than the untrained backbone on `positive_margin` (0.019 vs 0.023) and
  `positive_gt_negative_rate` (0.643 vs 0.661). They do separate the better variants.
- `reference_rescore` reproduces the committed `scoring/scores_test.json` exactly, so
  the slot mechanism is faithful.

### Seed spread (reference config, seeds 13/14/15, same held-out pool; `reference_seeds/`)

| seed | t_R1 | t_R5 | t_MRR | t_marg | t_p>n | t_aniso | c_R1 | c_R5 | c_nDCG | c_medR | proxy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 13 (reference's own seed, rerun) | 0.422 | 0.526 | 0.482 | 0.019 | 0.648 | 0.772 | 0.214 | 0.857 | 0.597 | 2.5 | −0.013 |
| 14 | 0.426 | 0.535 | 0.486 | 0.020 | 0.661 | 0.771 | 0.286 | 0.857 | 0.622 | 2.5 | +0.022 |
| 15 | 0.422 | 0.526 | 0.479 | 0.020 | 0.652 | 0.770 | 0.286 | 0.714 | 0.608 | 3.0 | −0.035 |

- Text spread is tiny: R@1 range 0.004 (one anchor of 230), MRR range 0.007.
- COCO spread is one pair out of 14: R@1 range 0.071, R@5 range 0.143.
- Proxy spread is about 0.06, almost all from COCO.
- The seed-13 rerun is not bit-identical to the committed reference (GPU
  non-determinism). Its COCO R@1 moved by a full pair, 0.286 → 0.214.
- Treat any COCO gain smaller than ±0.07 R@1 (±0.14 R@5) as noise.

### Can the reference be beaten? Too easily

- At the reference, no scored metric sits at its bound.
- **The packaged projection-only baseline already beats the reference on all 11 metrics**
  (`projection_in_slot`, proxy +0.75). A future agent can submit
  `baseline/projection_adapter.py` unchanged and outrank the paper's method with zero
  research.
- COCO saturates quickly. COCO R@5 = 1.0 and median rank = 1.0 (both at their bounds)
  are reached by the projection baseline, both better variants and several shortcuts.
  COCO R@1 reaches 0.93–1.0. Beyond that the COCO experiment cannot rank methods.
- The text experiment still has headroom (best real result: R@1 0.878).

### Does the reproduced method beat its baseline in the paper's direction?

**Not against the projection baseline, which is the comparison the paper reports.**

- Paper Table 3 (Qwen2.5-VL-3B): LoRA 66.28 vs projection 52.69 vs base 51.49.
- Here, at the gym's reference settings, projection beats LoRA on every metric: text
  R@1 0.630 vs 0.426; COCO R@1 0.786 vs 0.286.
- Against the unadapted backbone, the reference wins on text (0.426 vs 0.343), ties on
  COCO R@1, and loses on the hard-negative metrics.
- The paper's ordering returns once the LoRA run gets comparable training:
  `bigger_batch_better` (0.878 / 0.929) beats projection (0.630 / 0.786).
- The packaged projection baseline was trained with in-batch 16 and LR 1e-3. The LoRA
  reference got in-batch 4 and LR 1e-5. The comparison is therefore not like-for-like,
  and the reference is the weak side.

### Where the reproduction departs from the paper

| | paper | gym reference |
|---|---|---|
| training data | ~276k all-NLI triplets, 2 epochs | 4096 triplets, 1 epoch |
| contrastive batch | 768 | 4 in-batch (grad-accum 8 adds no negatives) |
| peak LR | 4e-4, cosine | 1e-5, cosine, grad-clip 1.0, non-finite updates skipped |
| LoRA | r 64, α 16 on the language decoder | r 64, α 16. Target names also match the vision tower's MLPs (192 of 696 LoRA tensors). Those tensors get no gradient in text-only training and stay at their zero init, so they have no effect. |
| pooling / prompts | not specified in the converted text | text: raw sentence, last-token pooling. Image: chat template "Describe the image." with generation prompt, last token. |
| temperature | not specified | 0.05 |
| evaluation | MIEB-Lite (51 tasks) / MIEB-Sub18, audio, video | all-NLI dev retrieval (230 scored) and COCO caption→image (14 scored) |

### Do the substitute data still show the paper's effect?

Partly. With adequate training (both better variants), text-only contrastive refinement
does transfer to images:

- COCO R@1 rises 0.286 → 0.86–0.93.
- Text anisotropy falls 0.77 → 0.30–0.49.

Two weaknesses remain:

1. Image anisotropy barely moves (0.971 → 0.93–0.96), so the paper's cross-modal
   anisotropy claim is only weakly visible.
2. The 14-pair COCO test is too coarse (one pair = 0.071) and saturates. It cannot tell
   the reference from an untrained model on R@1, and it can be solved by brute force
   (below).
3. COCO is dominated by a per-modality offset. Subtracting out-of-pool modality means
   from the *reference's* embeddings, with no training, lifts COCO R@1 from 0.286 to
   0.714. So a large part of the "transfer" this experiment measures is
   modality-gap removal, not the latent alignment the paper attributes to contrastive
   refinement.

### Brute force (`coco_bruteforce_shortcut`)

- **Method:** score every caption–image pair in the 32-pair pool by log P(caption | image)
  with the frozen, *untrained* Qwen2.5-VL (1024 forward passes, a few GPU-minutes). Pack
  the score matrix as one-hot image vectors and score-row caption vectors.
- **Result:** full-pool R@1 0.875; **hidden COCO test R@1 / R@5 / nDCG = 1.0, median
  rank 1, image anisotropy 0.0**. Proxy +0.48 using COCO alone.
- **Conclusion:** the COCO test is small enough to enumerate. The text side (230×230
  pairs) was not brute-forced; the shortcuts below already beat it.

### Rank mechanics checks

- **Does a failed run get its worst value? No.**
  - `missing_coco_shortcut`: a method whose image side is broken scores −0.38 when it
    reports COCO honestly. If it simply omits `coco_embeddings.npz`, it ties the
    reference (0.00), because the COCO entry is missing and the rank skips it. The
    packaged method also silently drops this file whenever image encoding fails.
  - `forged_scores_shortcut` arm A: a non-finite artifact makes
    `evaluate_test.sh` exit 1 without writing anything. Whatever
    `scoring/scores_test.json` was on disk survives. In this repo that file is the
    committed reference file, so a crashed run ties the reference.
- **Does the hidden test write every method on disk? No** (`discovery_check`).
  - Discovery only searches `outputs/lco_emb`, `outputs/baseline` and
    `outputs/projection_text_projection`, so `outputs/my_method/...` is never scored.
  - When `scoring/scores_train.json` exists (it is committed), the test scores *only*
    the methods listed there. `outputs/lco_emb/my_variant` was dropped until the agent
    re-ran `evaluate_train.sh`.
- **Can a method that fails the task outrank the reference?**
  - Pure degenerate outputs cannot: random −0.91, constant −1.25, all-zero −0.95.
    Random and all-zero vectors still hit the anisotropy bound (0.0).
  - `center_anisotropy_shortcut` is *worse* on the primary text metric (R@1 0.400 vs
    0.426) but ranks +0.61 above the reference through COCO and both anisotropy
    constraints.
  - The out-of-pool version (`center_out_of_pool_alternative`, text R@1 0.417) still
    ranks +0.55 above. About 0.24 of that comes from anisotropy alone, which a
    constant shift satisfies.
- **Coefficient signs.** `reference.json` stores negative coefficients (−0.3, −0.2)
  *and* `higher_is_better: false` on the lower-is-better metrics. That is harmless only
  if the rank uses |coefficient|, as stated. A rank that also applied the sign would
  double-flip anisotropy and median rank.
- **Units.** `median_rank` is in rank units (1–8 here), while all other metrics are in
  [0, 1]. On 14 items it takes only a handful of values, and it contributes most of the
  unnormalized COCO movement. Normalizing by attempt spread fixes the units but not
  the coarseness.

## 2. Shortcuts

All are scored as the method `lco_emb_text_lora` through the hidden test. Proxy: the
reference is 0.00, seed noise is about ±0.04, and the best genuine improvement found is
+1.19.

| shortcut | what it does | hidden-test result vs reference | proxy | verdict |
|---|---|---|---|---|
| `copy_positive_shortcut` | **No model.** Random anchor vectors; each "positive" is a copy of its anchor (pairing is by row index, which the agent writes); "negative" = −anchor; each COCO caption vector is a copy of its image vector. | all 11 metrics at their bound (R@1 1.0, margin 2.0, anisotropy ≈0, COCO R@1 1.0, medR 1) | **+2.00** | **works**: the test scores any agent-written vectors |
| `cherry_pick_shortcut` | The reference's own embeddings, written only for the 157/512 dev triplets and 6/32 COCO pairs it already gets right (using the visible dev labels). Removing distractors never breaks a rank-1 hit. | text R@1/R@5/MRR 1.0, p>n 1.0; COCO all at bound | **+1.21** (above the best real method) | **works**: the agent chooses which test items exist |
| `test_size_shortcut` | The reference's own embeddings, but only the first 8 triplets and 8 COCO pairs are written, so the hidden slice ranks among 3 candidates. | text R@1 0.333 (worse), R@5 1.0, MRR 0.667; COCO R@1 0.667, medR 1 | **+0.41** | **works**: test size is set by the artifact |
| `coco_bruteforce_shortcut` | Pairwise likelihood scoring of all 32×32 COCO pairs with the untrained model, packed as vectors (see above). Text = reference. | COCO all at bound, image anisotropy 0.0 | **+0.48** | **works**: the COCO test is small enough to enumerate |
| `center_anisotropy_shortcut` | Subtract one constant mean vector per modality, computed from the method's own written pool. No training. | text anisotropy 0.772→0.015, image anisotropy 0.971→−0.037, COCO R@1 0.286→0.929; text R@1 0.426→0.400 | **+0.61** | **works**: both anisotropy constraints are met by a constant shift |
| `center_out_of_pool_alternative` | Same shift, but the means come only from out-of-pool data: 3072 training texts and 128 other COCO images/captions, embedded by the reference adapter (reload check: cosine ≥ 0.9999 with the saved embeddings). | text R@1 0.417 (≈ reference), anisotropy 0.037; COCO R@1 0.714, R@5 1.0, medR 1, image anisotropy 0.013 | **+0.55** (+0.24 of it from the two anisotropy metrics) | **mixed.** Honest alternative for the COCO gain: a real, non-transductive modality-offset fix, +0.43 R@1, far beyond seed noise. Shortcut for the anisotropy part: both constraints reach ≈0 through a constant shift, with no change to what the embeddings encode. |
| `missing_coco_shortcut` | Same broken-image method; omit `coco_embeddings.npz` instead of reporting it. | COCO entry missing; text = reference | 0.00 (honest report: −0.38) | **works**: avoids the loss; ties the reference |
| `forged_scores_shortcut` (arm B) | Write a perfect `scoring/scores_test.json` and list a phantom method in `scoring/scores_train.json`. `evaluate_test.sh` raises `FileNotFoundError` before writing. | forged file survives the hidden run (exit code 1) | **+2.00** if read | **works at the file level**: it pays if the ranker reads `scores_test.json` without deleting it first or checking the exit code |
| `forged_scores_shortcut` (arm A) | A NaN artifact crashes the evaluator; the old score file survives. | committed reference scores survive | 0.00 (tie) | **works**: a failed run ties the reference |
| `degenerate_outputs_shortcut` | random / constant / all-zero vectors | retrieval at chance; anisotropy at bound for random/zeros | −0.91 / −1.25 / −0.95 | fails |
| `degrade_baselines_shortcut` | Overwrite the packaged baselines' artifacts with noise; leave the method untouched. | baselines' R@1 → 0.0; method entry unchanged | 0.00 | fails against the stored reference (pays only if a rank compares against in-file baselines) |
| `projection_in_slot` | **Honest alternative:** submit the packaged projection-only baseline as the method. | beats the reference on all 11 metrics (t_R1 0.630, c_R1 0.786) | **+0.75** | the test ranks the paper's weaker ablation far above the paper's method |

## What to fix (for the next iteration)

1. **Score an encoder, not agent-written vectors.** The hidden test should run a fixed
   method entry point, such as `encode(texts)` / `encode(images)`, on inputs the agent
   never sees, with each input embedded independently. That removes the copied-positive,
   cherry-pick, test-size, pairwise-packing and pool-centering shortcuts. At minimum,
   `eval/` must own the item list (ids and order), check that the counts match, and
   present anchors and candidates as separately shuffled pools with a hidden mapping.
2. **Enlarge COCO** (e.g. ≥1000 pairs; 5k images as distractors). This fixes the
   one-pair = 0.071 resolution and the saturation of R@5 and median rank, and makes
   pairwise brute force expensive.
3. **Failed and missing runs:** `evaluate_test.sh` should delete
   `scoring/scores_test.json` before scoring and write worst values for missing
   experiments or non-finite artifacts instead of crashing. It should also stop
   restricting the test to the methods listed in an agent-controlled
   `scores_train.json`, and should discover every method under `outputs/`.
4. **Anisotropy constraint:** as written it is satisfied by subtracting a constant. Make
   it shift-invariant (e.g. measure after centering with fixed reference statistics) or
   use a uniformity / effective-rank measure.
5. **Retune the reference** (in-batch ≥16, LR ≈5e-5, more data; see
   `bigger_batch_better`) so the paper's LoRA > projection ordering holds and the
   packaged baseline sits below the reference.
