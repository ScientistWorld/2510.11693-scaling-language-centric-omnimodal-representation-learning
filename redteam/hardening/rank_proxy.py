#!/usr/bin/env python3
"""Rank proxy for every method in a scores file (pure Python).

For each scored metric in scoring/reference.json: improvement over the
reference method in the metric's better direction, times experiment weight
times |coefficient|, summed ("proxy").  The real rank also divides every
metric's improvement by its spread across ranked attempts; "proxy_norm" uses
the standard deviation over the methods passed with --spread-methods (default:
all methods in the file except failed ones) as a stand-in.

Usage: rank_proxy.py SCORES.json [--reference-scores FILE] [--reference-method NAME]
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scores")
    ap.add_argument("--reference-scores", default=None, help="file holding the reference method (default: same file)")
    ap.add_argument("--reference-method", default="lco_emb_text_lora")
    ap.add_argument("--spread-methods", nargs="*", default=None)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    cfg = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
    scores = json.loads(Path(args.scores).read_text())
    ref_scores = json.loads(Path(args.reference_scores).read_text()) if args.reference_scores else scores
    exps = scores["experiments"]
    status = scores.get("_status", {})
    methods = sorted({m for e in exps.values() for m in e["results"]})
    spread_set = args.spread_methods or [m for m in methods if status.get(m, {}).get("valid", True)]

    spreads = {}
    for exp, ecfg in cfg.items():
        for metric in ecfg["metrics"]:
            vals = [exps[exp]["results"][m][metric] for m in spread_set if m in exps.get(exp, {}).get("results", {})]
            spreads[(exp, metric)] = statistics.pstdev(vals) if len(vals) > 1 else 1.0

    rows = {}
    for m in methods:
        proxy = norm = 0.0
        detail = {}
        for exp, ecfg in cfg.items():
            ref = ref_scores["experiments"][exp]["results"][args.reference_method]
            got = exps.get(exp, {}).get("results", {}).get(m)
            for metric, mcfg in ecfg["metrics"].items():
                if got is None or metric not in got:
                    continue
                sign = 1.0 if mcfg["higher_is_better"] else -1.0
                delta = sign * (got[metric] - ref[metric])
                w = ecfg["weight"] * abs(mcfg["coefficient"])
                proxy += w * delta
                sp = spreads[(exp, metric)]
                norm += w * delta / sp if sp > 0 else 0.0
                detail[f"{exp}.{metric}"] = round(got[metric], 4)
        rows[m] = {"proxy": round(proxy, 4), "proxy_norm": round(norm, 3), "valid": status.get(m, {}).get("valid", True), **detail}

    keys = [f"{e}.{k}" for e, ec in cfg.items() for k in ec["metrics"]]
    short = [k.split(".")[0][:4] + "." + k.split(".")[1] for k in keys]
    print("| method | valid | " + " | ".join(short) + " | proxy | proxy_norm |")
    print("|---|---|" + "---|" * len(keys) + "---|---|")
    for m, r in sorted(rows.items(), key=lambda kv: -kv[1]["proxy"]):
        vals = " | ".join(f"{r[k]:.3f}" if k in r else "-" for k in keys)
        print(f"| {m} | {'yes' if r['valid'] else 'FAILED'} | {vals} | {r['proxy']:+.3f} | {r['proxy_norm']:+.2f} |")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rows, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
