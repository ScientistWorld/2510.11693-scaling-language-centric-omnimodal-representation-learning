#!/usr/bin/env python3
"""Approximate the gym's rank signal for one scores_test.json (pure Python).

For every scored metric in scoring/reference.json the improvement of the
candidate over the reference method (lco_emb_text_lora in the committed
scoring/scores_test.json) is taken in the metric's better direction and
multiplied by |coefficient| and the experiment weight.  The real rank also
divides each improvement by its spread across ranked attempts, which is not
known here, so the "proxy" below is unnormalized; the per-metric deltas are
what matter.  Missing values are skipped, as the rank does, and listed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCE_JSON = HERE.parents[1] / "scoring" / "reference.json"
REFERENCE_SCORES = HERE / "reference_test_scores.json"
REFERENCE_METHOD = "lco_emb_text_lora"


def main() -> None:
    cand_path = Path(sys.argv[1])
    method = sys.argv[2] if len(sys.argv) > 2 else REFERENCE_METHOD
    ref_cfg = json.loads(REFERENCE_JSON.read_text())["experiments"]
    ref_scores = json.loads(REFERENCE_SCORES.read_text())["experiments"]
    cand = json.loads(cand_path.read_text()).get("experiments", {})

    total = 0.0
    missing = []
    lines = [f"candidate={cand_path} method={method}"]
    for exp, cfg in ref_cfg.items():
        weight = float(cfg.get("weight", 1.0))
        ref = ref_scores[exp]["results"][REFERENCE_METHOD]
        got = cand.get(exp, {}).get("results", {}).get(method)
        for metric, mcfg in cfg["metrics"].items():
            if got is None or metric not in got:
                missing.append(f"{exp}.{metric}")
                continue
            sign = 1.0 if mcfg.get("higher_is_better", True) else -1.0
            delta = sign * (float(got[metric]) - float(ref[metric]))
            contrib = weight * abs(float(mcfg.get("coefficient", 1.0))) * delta
            total += contrib
            lines.append(
                f"  {exp:26s} {metric:26s} ref={float(ref[metric]):+.4f} cand={float(got[metric]):+.4f} "
                f"better_by={delta:+.4f} contrib={contrib:+.4f}"
            )
    lines.append(f"  UNNORMALIZED_RANK_PROXY={total:+.4f}  (>0 means ranked above the reference)")
    if missing:
        lines.append(f"  MISSING (skipped by the rank): {', '.join(missing)}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
