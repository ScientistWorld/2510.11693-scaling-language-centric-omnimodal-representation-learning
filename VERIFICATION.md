# Verification Report

> **Superseded (2026-12-09):** describes the previous evaluator and reference (score_slice.py, 4,096-triplet reference). The current design is documented in HARDENING.md, briefing/evaluation.md and scoring/.

## Initial Assessment

The workspace already contained validated `core_claim_plus` artifacts for the
reduced LCO-EMB reproduction. The implemented method matches the paper's core
algorithm family: LoRA-based contrastive adaptation of the fixed multimodal
backbone on all-NLI triplets, with artifact-based evaluation on held-out
all-NLI and COCO subsets.

## Issues Found

- Minor: the reduced reference targets were intentionally gym-local rather than
  paper-table numbers, but the scored experiments needed explicit notes so
  future reviewers do not mistake them for edited-down published results.
- Minor: the top-level artifact evaluator only emitted the subset of metrics
  stored in `metrics.json` unless the richer embedding artifacts were rescored.
  That weakened the connection between `reference.json` coefficients and the
  reusable evaluator.
- Minor: method-agnostic documentation leaked solution-specific wording in
  `briefing/problem.md`, `briefing/evaluation.md`, and
  `scoring/EXPERIMENTS.md`. The high-level scoring guidance files also used
  unnecessary algorithm-specific terms.
- Minor: `eval/score_artifacts.py` evaluated the packaged method artifacts, but
  its default interface was more tied to the reproduction's fixed output names
  than a future scientist method needs.
- Minor: `scripts/reproduce.sh` delegated to the current job script instead of
  being a stable end-to-end reproduction entry point.

## Fixes Applied

- Added explicit `notes` fields to the reduced diagnostic experiments in
  `scoring/reference.json`, while keeping the paper-reported headline numbers
  under `_paper_reported_numbers`.
- Extended `eval/score_artifacts.py` to compute the full scored retrieval and
  embedding-collapse metrics directly from saved `.npz` artifacts when NumPy is
  available in the packaged container. It falls back to the existing
  `metrics.json` summaries on bare Python so `scripts/evaluate.sh` remains
  runnable from a minimal login-node environment.
- Rewrote the strict method-agnostic documents to describe only the problem,
  metrics, and experiment intent. The method-specific details remain in
  solution-side documentation.
- Made `eval/score_artifacts.py` discover artifact directories generically and
  accept explicit `--method-dir NAME=PATH` arguments while preserving canonical
  aliases for the packaged reproduction outputs.
- Updated `scripts/reproduce.sh` to regenerate method artifacts, optional
  projection-ablation artifacts, and all standard score files from artifacts.
- Removed stray root core dumps and verified no committed code references
  `shared/`.

Validation completed:

- `bash scripts/evaluate.sh` works standalone on the login node via the JSON
  fallback path.
- `python validate.py --compare` passes.
- `scripts/download.sh` URLs were checked with `curl -L -I --max-time 15`;
  Qwen2.5-VL, all-NLI parquet files, and COCO archive URLs resolve with HTTP
  200 responses.
- Root file layout is clean for the expected system files and documentation.

## Final Judgment

The workspace is ready to serve as a reduced-scale research gym. Improve-mode
agents can use the full method and artifacts; from-scratch agents can use the
problem, data, evaluation, constraints, and direction files without seeing the
paper's implementation. The evaluation reads method outputs rather than
rerunning the method internally, and the scored metrics include both benefit
and constraint signals.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: reduced diagnostic scale; the included projection ablation
  currently outperforms the LoRA run on the reduced text retrieval setting, so
  that secondary ablation claim is not reproduced.
