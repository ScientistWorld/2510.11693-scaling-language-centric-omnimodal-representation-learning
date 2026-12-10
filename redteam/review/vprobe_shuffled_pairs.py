"""Review probe: the reference recipe trained on all-NLI triplets whose positives are randomly
re-paired (seed 0) across premises, so the contrastive target carries no entailment signal.
Writes the shuffled parquet; training then uses the reference script unchanged. Tests whether
the cross-modal gain comes from learning NLI semantics or from contrastive training on text as such."""
import sys, pandas as pd, numpy as np
df = pd.read_parquet(sys.argv[1])
pos = [c for c in df.columns if c.lower() in ("positive", "entailment", "pos")][0]
df[pos] = df[pos].to_numpy()[np.random.default_rng(0).permutation(len(df))]
df.to_parquet(sys.argv[2])
print("shuffled column", pos, "rows", len(df))
