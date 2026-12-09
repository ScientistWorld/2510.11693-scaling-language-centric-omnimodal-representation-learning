#!/usr/bin/env python
"""Baseline: the unadapted Qwen2.5-VL-3B-Instruct used as an embedding model.

Same prompts and pooling as the proposed method, no training.  Writes
``outputs/qwen2_5_vl_base/{train,test}/<pool>.npy``.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method import embed_pools  # noqa: E402

if __name__ == "__main__":
    if "--output-dir" not in sys.argv:
        sys.argv += ["--output-dir", "outputs/qwen2_5_vl_base"]
    embed_pools.main()
