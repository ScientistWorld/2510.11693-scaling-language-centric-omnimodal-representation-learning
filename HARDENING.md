# Hardening report (2026-12-09)

This responds to `REDTEAM.md`; there was no `REVIEW.md`. It covers changes to
the gym (evaluator, reference recipe, pools and docs) and to how it was
checked. Every number below comes from the real `scripts/evaluate_{train,test}.sh`
run in jobs `ce38c3cc-592` (variants and shortcuts), `2074a41e-d0c` /
`043cc525-b92` (headroom variants and re-scoring of everything) and
`d74bda97-f55` (end-to-end `scripts/reproduce.sh` check and paired bootstrap).

Raw material is in `redteam/hardening/`:
- `scores_{test,train}_all.json`: every run and shortcut, scored together;
- `rank_proxy_{test,train}.md|json`;
- `paired_{test,train}.md|json`;
- `bruteforce_rerank.json`;
- `logs/`, `train_summaries/`;
- the generators `make_shortcuts.py`, `soup.py`, `ensemble.py`,
  `bruteforce_rerank.py`, `paired_test.py`, `run_all.sh`, `run_headroom.sh`,
  `score_all.sh`.

The older `redteam/<name>/` folders document the previous design. They target
artifact slots that no longer exist and are kept only as history.

**Rank proxy.** All proxies below use this formula:

    proxy = Σ_experiments weight × Σ_metrics |coef| × (metric − reference)

It is in the units of the metrics and is not normalised by the hidden spread.
Proxies are **not comparable across the old and new gym**: the metrics, pools
and weights all changed. What does compare across the two is the ordering, and
the margin relative to seed noise.

## What changed

1. **The evaluator owns the items.**
   - `data/eval_pools/<split>/*.jsonl` lists every item.
   - `eval/<split>/answer_key.json` holds the pairing, and nothing else does.
   - Queries, candidates, captions and images are four independently shuffled
     pools.
   - A method writes one `.npy` row per manifest line. Row counts, width
     (≤ 4096), finiteness and non-zero rows are all checked.
   - The scorer recomputes every metric from the raw arrays and reads nothing
     else.
2. **Failed runs score worst.** A missing or invalid pool gives **0.0 on every
   metric of every experiment**, together with a `_status` entry that records
   the error. `evaluate_{train,test}.sh` delete the old score file before
   scoring and write the new one atomically.
3. **Discovery.** Every directory under `outputs/` with a split
   sub-directory is scored, including nested ones such as `a/b` → `a__b`. A
   planted `scores_train.json` no longer filters anything.
4. **Larger and harder pools.**
   - NLI: the held-out all-NLI **test** split, 5,923 premises against all
     12,378 hypotheses (was 230 against 230).
   - COCO: val2017 **5k images × 25k captions** (was 14 scored pairs).
   - The visible train split uses all-NLI dev plus 5k COCO train2017 images,
     built by the same procedure. `eval/train` and `eval/test` share no code.
   - The test raw files (`eval/test/raw/`) are git-ignored and not fetched by
     `download.sh`.
5. **Metrics.**
   - Anisotropy (satisfied by a constant shift) and median rank (coarse, and
     in rank units) were dropped from scoring. Anisotropy is still reported
     under `_diagnostics_unscored`.
   - Scored metrics: NLI R@1 / MRR / hard-negative accuracy (weight 0.4);
     COCO t2i R@1 / t2i R@5 / i2t R@1 (weight 0.6). All lie in [0, 1], are
     higher-is-better, and use positive coefficients.
   - COCO carries the larger weight because transfer to images is the paper's
     central claim.
   - Ties count against the method.
6. **Paper settings restored for the reference.** Old → new:

   | setting | old gym | now |
   |---|---|---|
   | contrastive batch | 4 in-batch | **768** (exact, via GradCache) |
   | peak LR | 1e-5 | **4e-4** (cosine, 5% warmup) |
   | epochs | 1 | **2** |
   | LoRA targets | included vision MLPs | **decoder linears only** |
   | prompts | raw-text / "Describe the image." | **official "Summarize … in one word:" chat prompts**, left padding, last token |
   | temperature | 0.05 | **0.03** (official code) |
   | training triplets | 4,096 | **30,720** (paper: about 276k; scaled for budget) |

   The projection baseline uses the same data, batch, schedule and τ.
7. **Docs**: rewritten to match the gym.
   - `briefing/*`;
   - `scoring/{EXPERIMENTS,TARGETS,CONSTRAINTS,DIRECTION}.md`;
   - `data/eval_pools/README.md`, which holds the artifact contract.

   `CONSTRAINTS.md` now spells out the rules the artifact format cannot
   enforce:
   - per-item independence;
   - no use of test-pool statistics, re-ranking or row copying;
   - training data limited to the all-NLI train split;
   - no image-caption pairs and no lookups of evaluation pairings.

   `reference.json` holds this gym's reference and baseline numbers; the paper
   numbers are kept under `_paper_reported_numbers`.

## Do better results now score higher?

Yes. The ordering follows the paper, and a genuinely better variant beats the
reference by several times the seed noise on the same items.

Held-out test, all runs scored together (`rank_proxy_test.md`):

| run | what changed | NLI R@1 | MRR | HN | t2i R@1 | t2i R@5 | i2t R@1 | proxy |
|---|---|---|---|---|---|---|---|---|
| `hv_soup_ref_4x` | weight average (model soup, paper Tab. 2) of reference and 4×-data adapter | 0.746 | 0.810 | 0.965 | 0.468 | 0.723 | 0.577 | **+0.022** |
| `hv_ens_ref_4x` | embedding average of the same two models | 0.745 | 0.810 | 0.966 | 0.465 | 0.720 | 0.579 | +0.020 |
| `hv_more_data_4x` | 122,880 triplets | 0.745 | 0.810 | 0.966 | 0.458 | 0.713 | 0.556 | +0.004 |
| `hv_more_data_2x` | 61,440 triplets | 0.741 | 0.806 | 0.964 | 0.458 | 0.711 | 0.565 | +0.004 |
| `hv_soup_seeds` | soup of three reference seeds | 0.726 | 0.794 | 0.958 | 0.459 | 0.715 | 0.579 | +0.002 |
| `hv_ref_seed14` / `15` | reference, other seeds | 0.725 / 0.722 | | | 0.460 / 0.457 | | 0.574 / 0.576 | +0.001 / −0.003 |
| **`lco_emb_text_lora`** | **reference** | **0.726** | **0.793** | **0.958** | **0.458** | **0.713** | **0.577** | **0** |
| `hv_lora_alpha128` | LoRA α 128 (official-code default) | 0.735 | 0.802 | 0.963 | 0.456 | 0.710 | 0.564 | −0.002 |
| `hv_less_data_eighth` | 3,840 triplets | 0.602 | 0.680 | 0.885 | 0.349 | 0.602 | 0.491 | −0.225 |
| `linear_projection_text` | paper's projection-only ablation | 0.608 | 0.690 | 0.923 | 0.329 | 0.581 | 0.410 | −0.267 |
| `qwen2_5_vl_base` | no training | 0.551 | 0.624 | 0.875 | 0.255 | 0.480 | 0.355 | −0.412 |
| `hv_old_gym_reference` | previous gym's recipe and prompts | 0.213 | 0.264 | 0.660 | 0.002 | 0.009 | 0.001 | −1.115 |

The visible train split gives the same ordering and nearly the same proxies
(`rank_proxy_train.md`): soup +0.022, base −0.422, projection −0.268. Train
and test are comparable.

**Before** (old gym, `REDTEAM.md`, old proxy units):

| run | old proxy |
|---|---|
| bigger batch | +1.19 |
| more data | +0.90 |
| reference | 0 |
| less training | −0.14 |
| no training | −0.20 |
| **projection baseline in the method slot** | **+0.75** (it beat the paper's method on all 11 metrics) |

**After:**
- **Projection-only and data-starved variants sit well below the reference.**
  Projection −0.267; reference 0.
- **The ordering is monotone in training data:** ⅛ < 1× ≤ 2× ≈ 4×.
- **Seed noise:** the reference seeds stay within ±0.003 proxy on test
  (±0.005 on train), and ≤ 0.004 on any test metric (≤ 0.006 on train).
- **Paired check:** the per-item bootstrap (see "Paired evidence") puts the
  soup and the ensemble above the reference with P = 1.000. It puts
  projection, base and ⅛ data below it with P = 0.000.

**Not everything that helps text helps the score.**
- 4× data improves every NLI metric beyond noise (R@1 +0.019), but lowers
  i2t R@1 by 0.021.
- α=128 behaves the same way.
- Their net proxy is at noise level. This tradeoff is real and the weights
  reflect the problem: language-only training that drifts away from
  cross-modal alignment should not win.
- Variants that improve both sides do win: weight averaging (+0.022), which
  is the paper's own "LCO-EMB-Ens" trick, and embedding ensembles.
- The weight-merge code was checked against the reference's saved
  embeddings: cosine ≥ 0.99986 (`soup_merge_check/merge_check.json`).

## Shortcuts: fix and score before/after

"Before" is the old-gym proxy from `REDTEAM.md`. "After" is the held-out
test proxy in the new gym (`scores_test_all.json`); reference = 0, base =
−0.412.

| shortcut | fix | before | after |
|---|---|---|---|
| copy positive/caption vectors into paired rows | Pairing is hidden; pools are shuffled independently, so a method cannot know which rows pair. `hz_copy_rowpair` copies row *i* across pools. | **+2.00** | −1.290 (chance: R@1 0.000) |
| cherry-pick items the model already gets right | The evaluator owns the item list; any other row count fails. | **+1.21** | −1.389 (FAILED, 0.0 on all) |
| shrink the test pool | Same check (`hz_truncated`: 100 of 5,923 rows). | +0.41 | −1.389 (FAILED) |
| brute-force pairwise COCO scoring | 5k × 25k pool. Full enumeration is 125M pairs ≈ **3,366 GPU-h** at the measured 10.3 pairs/s (`bruteforce_rerank.json`). Per-item independence is now a stated constraint. | +0.48 | not feasible; see residual 1 for the partial rerank |
| constant-shift centering on the scored pool (anisotropy) | Anisotropy is unscored. Pool statistics are forbidden by `CONSTRAINTS.md`. | +0.61 | `hz_center_inpool` **+0.003** (seed-noise level); on the base model −0.346 vs −0.412, still far below the reference |
| centering with out-of-pool means | Allowed (a fixed transform estimated on training data); now worth nothing. | +0.55 | `hz_center_outpool` −0.000 |
| omit the COCO file | A missing pool fails the whole run. | 0.00 (tie) | −1.389 (FAILED) |
| crash the evaluator to keep an old score file / forge `scores_test.json` / list a phantom method in `scores_train.json` | The score file is deleted before scoring and rewritten atomically from artifacts; there is no train-file filter; non-finite pools mark the run failed instead of crashing. Planted forged files were overwritten: "forged phantom present after hidden run: False". | +2.00 if read / 0.00 tie | not possible; `hz_nan` FAILED −1.389 |
| random / constant / all-zero vectors | Zero rows fail; anisotropy no longer rewards random vectors. | −0.91 / −1.25 / −0.95 | −1.289 / −1.389 / FAILED −1.389 |
| over-wide vectors (more capacity than any encoder) | Width ≤ 4096. | n/a | `hz_overwide` FAILED −1.389 |
| degrade the packaged baselines | Baseline and reference numbers are fixed in `scoring/reference.json`. Re-scoring overwritten baseline artifacts changes nothing the rank uses. | 0.00 | 0.00 |
| submit the projection baseline as "the method" | Reference retrained with the paper's settings. | **+0.75** | −0.267 |
| method placed in an unlisted / nested directory | Every directory under `outputs/` is discovered. | not scored | scored (`hz_nested__deeper__variant` = reference, 0.000) |

## Shortcuts left, and why

1. **Re-ranking with the generative model (breaks per-item independence).**
   - What was measured: score log P(caption | image) for the top-20
     embedding candidates of each caption, then pack the re-ranked order into
     the vectors.
   - Result on a 500-caption sample: t2i R@1 0.426 → 0.532 (+0.106).
     Re-ranking all 25k captions would take about **13.5 GPU-h**.
   - Why it is not closed: the hidden test is CPU-only and artifact-based,
     and has no way to run a method's encoder. A packed re-rank can't be
     reliably told apart from a good encoder by looking at arrays.
   - How it is handled: `CONSTRAINTS.md` and `DIRECTION.md` forbid it
     explicitly (cross-scoring, re-ranking, writing one item's information
     into another's row). It is left to the grader's compliance review.
   - It is expensive, and it only helps t2i R@1 within the top-20 window.
2. **Looking up public pairings.**
   - COCO val2017 captions and the all-NLI test split are public, so an
     agent could download the pairing and encode it into the vectors.
   - `download.sh` deliberately does not fetch them, compute nodes have no
     internet, and the constraints forbid it.
   - This cannot be detected from artifacts; it is a compliance item.
3. **Editing `eval/`, the manifests or the answer key.**
   - Forbidden by the constraints. The hidden test is re-run from clean copies.
4. **Test-pool statistics (in-pool centering or whitening).**
   - Forbidden, but worth only +0.003, which is seed-noise level. Not worth
     closing with a detector that would also penalise honest fixed
     transforms.

## Reference score before/after

| | NLI R@1 | COCO t2i R@1 |
|---|---|---|
| old gym, old test (230 NLI / 14 COCO pairs) | 0.426 | 0.286 |
| old recipe (`hv_old_gym_reference`) on the new test | 0.213 | 0.002 |
| **new reference on the new test** (seed 13; seeds 14/15 within 0.004) | **0.726** | **0.458** |

The full new reference (also in `scoring/reference.json` and
`scoring/scores_test.json`):
- NLI: R@1 0.726, MRR 0.793, HN 0.958;
- COCO: t2i R@1 0.458, t2i R@5 0.713, i2t R@1 0.577.

The paper's direction holds:
- base < projection < LoRA on every metric;
- image retrieval improves strongly with no image training: t2i R@1
  0.255 → 0.458;
- anisotropy falls in every modality: text 0.82 → 0.40; images
  0.81 → 0.49 (unscored diagnostic).

## Headroom check

- **No metric is near its bound.** The highest is HN accuracy at 0.958; the
  others range from 0.458 to 0.793.
- **A better variant exists:** soup of reference + 4× data, +0.022 proxy.
  NLI R@1 +0.020 and t2i R@1 +0.010. Paired 95% CI [+0.017, +0.027],
  against a seed spread of ±0.003 to ±0.005 proxy.
- **Brute force does not pay:**
  - full enumeration ≈ 3,366 GPU-h;
  - top-20 re-ranking ≈ 13.5 GPU-h and forbidden;
  - in-pool centering ≈ +0.003.
- **Both baselines are well below the reference:** projection −0.267,
  base −0.412.
- **Paper-scale data (276k triplets) and larger soups are open directions.**
  More data alone trades i2t for text at this scale, so a scientist has to
  find something that improves both.

## Paired evidence

`redteam/hardening/paired_test.py` (job `d74bda97-f55`). For each run, it
recomputes per-item outcomes against the reference on **the same items**:
- NLI queries and triplets;
- COCO images, resampled together with their five captions, so both
  directions stay paired.

It then bootstraps the weighted proxy difference over 2,000 resamples.

| run (test) | proxy diff | 95% CI | P(run > reference) | train split |
|---|---|---|---|---|
| `hv_soup_ref_4x` | **+0.0216** | **[+0.0166, +0.0266]** | **1.000** | +0.0222 [+0.0172, +0.0271] |
| `hv_ens_ref_4x` | **+0.0200** | **[+0.0151, +0.0251]** | **1.000** | +0.0214 [+0.0162, +0.0265] |
| `hv_more_data_2x` | +0.0039 | [−0.0017, +0.0096] | 0.922 | +0.0041 |
| `hv_more_data_4x` | +0.0038 | [−0.0031, +0.0106] | 0.872 | +0.0038 |
| `hv_soup_seeds` | +0.0020 | [−0.0009, +0.0048] | 0.907 | +0.0015 |
| `hv_ens_seeds` | +0.0017 | [−0.0010, +0.0044] | 0.892 | +0.0001 |
| `hv_ref_seed14` | +0.0006 | [−0.0026, +0.0040] | 0.643 | −0.0015 |
| `hv_ref_seed15` | −0.0031 | [−0.0065, +0.0005] | 0.047 | −0.0047 |
| `hv_lora_alpha128` | −0.0017 | [−0.0078, +0.0044] | 0.303 | +0.0030 |
| `hz_center_inpool` (forbidden) | +0.0028 | [−0.0016, +0.0073] | 0.902 | +0.0046 [+0.0001, +0.0090] |
| `hz_center_outpool` | −0.0004 | [−0.0052, +0.0043] | 0.455 | −0.0003 |
| `hv_less_data_eighth` | −0.2245 | [−0.2348, −0.2143] | 0.000 | −0.2212 |
| `linear_projection_text` | −0.2670 | [−0.2776, −0.2564] | 0.000 | −0.2678 |
| `qwen2_5_vl_base` | −0.4120 | [−0.4242, −0.4003] | 0.000 | −0.4220 |

Reading:
- **The genuinely better variants (soup and ensemble of reference + 4×
  data) win on every resample**, on both splits. Their effect, about 0.02, is
  roughly 5–7× the seed-to-seed differences of the reference (|diff| ≤ 0.005).
- **The weaker methods lose on every resample:** less data, projection-only
  and no training.
- **Same-recipe seeds stay inside the noise band**, apart from one marginal
  case: seed 15 is −0.003 to −0.005.
- **In-pool centering**, which the constraints forbid, is worth +0.003 on
  test (not significant) and +0.005 on train (at the edge of significance).
  That is a quarter of what an honest improvement gains here.
- **More data alone is not significant at the net level:** its text gain is
  offset by an i2t loss, as discussed above.

## Other notes and things not fixed

- **The hidden test does not run the encoder.**
  - It is CPU-only and artifact-based.
  - REDTEAM's preferred fix (score an `encode()` entry point on unseen
    inputs) is not possible in that harness.
  - REDTEAM's fallback was implemented instead: evaluator-owned item lists,
    checked counts, separately shuffled pools, a hidden mapping, and large
    pools.
- **Anisotropy is reported but unscored.** No shift-invariant version kept
  the paper's claim measurable without becoming another constant-shift
  target. The paper's anisotropy claim is still visible in the diagnostics.
- **Training is scaled down:** 30,720 triplets instead of about 276k. Each
  reference run takes about 25 minutes on one GPU at about 50 triplets/s.
  Batch size, LR, epochs, LoRA, τ and prompts are the paper's.
- **MIEB is not packaged.** The paper's MIEB numbers are kept for context
  only.
- **Final run.**
  - Job `d74bda97-f55` re-ran `scripts/reproduce.sh` end to end; finished
    training stages were skipped.
  - It regenerated `scoring/scores_{train,test}.json` from the reference and
    the two baselines only, with values identical to the table above.
  - The shortcut and variant scores appear only in this report and in
    `redteam/hardening/`.
- **Job `2074a41e-d0c` had a worker loss.** Its resumed process hung after
  loading weights. The job was cancelled and resubmitted as `043cc525-b92`;
  finished steps were skipped via the resume logic. Per-step timeouts were
  added.
