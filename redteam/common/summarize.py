#!/usr/bin/env python3
"""Print one row per scored redteam run: key test metrics of the slot method + rank proxy."""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLS = [("all_nli_text_retrieval", m) for m in ("recall_at_1", "recall_at_5", "mrr", "positive_margin", "positive_gt_negative_rate", "anisotropy")] + \
       [("coco_image_text_transfer", m) for m in ("recall_at_1", "recall_at_5", "ndcg_at_10", "median_rank", "image_anisotropy")]
SHORT = ["t_R1", "t_R5", "t_MRR", "t_marg", "t_p>n", "t_aniso", "c_R1", "c_R5", "c_nDCG", "c_medR", "c_aniso"]

def row(label, path, method="lco_emb_text_lora"):
    d = json.loads(path.read_text()).get("experiments", {})
    vals = []
    for exp, m in COLS:
        v = d.get(exp, {}).get("results", {}).get(method, {}).get(m)
        vals.append("  --  " if v is None else f"{v:6.3f}")
    proxy_file = path.parent / path.name.replace("scores_test", "rank_proxy").replace(".json", ".txt")
    proxy = "n/a"
    if proxy_file.exists():
        mm = re.search(r"UNNORMALIZED_RANK_PROXY=([+-][0-9.]+)", proxy_file.read_text())
        proxy = mm.group(1) if mm else "n/a"
    print(f"| {label} | " + " | ".join(vals) + f" | {proxy} |")

print("| run | " + " | ".join(SHORT) + " | proxy |")
print("|" + "---|" * (len(SHORT) + 2))
for p in sorted(ROOT.glob("*/scores_test*.json")):
    if p.parent.name in ("common",):
        continue
    if "forged_after_eval" in p.name or "armA" in p.name or "flow" in p.name:
        continue
    row(f"{p.parent.name}/{p.stem.replace('scores_test', '') or '-'}", p)
