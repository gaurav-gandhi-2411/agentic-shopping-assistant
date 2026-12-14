"""Latency of the added steps and equivalence of the fast mask with the full rule (offline).

1. gender_text_conflict_mask (prefiltered) == has_gender_text_conflict on every catalogue row.
2. Index-load cost of the mask build (both genders).
3. retriever.search with and without the exclusion, arms interleaved (same warm retriever, same
   queries) so drift and cache state hit both arms equally; mean / p50 / p95 over N paired runs.

Usage:
    ASA_EVAL_INDEX_DIR=<data/processed/unified> ENCODER_BACKEND=torch python latency.py
"""

from __future__ import annotations

import os
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("ENCODER_BACKEND", "torch")

from eval_model import _build_components  # noqa: E402

from src.catalogue.cleaning import gender_text_conflict_mask, has_gender_text_conflict  # noqa: E402

DATA = Path(os.environ["ASA_EVAL_INDEX_DIR"])
retriever = _build_components(need_agent=False, data_dir=DATA)["retriever"]
names = retriever.catalogue_df["prod_name"]

print("== 1. fast mask == full rule on every row ==")
for g in ("women", "men"):
    full = [has_gender_text_conflict(n, g) for n in names.fillna("")]
    fast = gender_text_conflict_mask(names, g).tolist()
    print(f"{g:6s} rows {len(full)} flagged full {sum(full)} fast {sum(fast)} identical {full == fast}")

print("\n== 2. index-load cost of the mask build ==")
ts = []
for _ in range(5):
    t0 = time.perf_counter()
    for g in ("women", "men"):
        gender_text_conflict_mask(names, g)
    ts.append((time.perf_counter() - t0) * 1e3)
print(f"both genders, {len(names)} rows: median {statistics.median(ts):.0f} ms "
      f"(min {min(ts):.0f}, max {max(ts):.0f}, 5 runs)")

print("\n== 3. retriever.search, interleaved arms ==")
CASES = [("kurta for women", {"gender": "women"}), ("men's shirt", {"gender": "men"}),
         ("dupatta for women", {"gender": "women", "product_type_name": "dupatta"}),
         ("lehenga for sangeet", {"gender": "women", "product_type_name": "lehenga"})]
N = 30
for q, f in CASES:
    off, on = [], []
    for _ in range(3):  # warm-up, discarded
        retriever.search(q, top_k=20, filters=f, exclude_gender_conflict=False)
    for _ in range(N):
        for flag, bucket in ((False, off), (True, on)):
            t0 = time.perf_counter()
            retriever.search(q, top_k=20, filters=f, exclude_gender_conflict=flag)
            bucket.append((time.perf_counter() - t0) * 1e3)
    off.sort()
    on.sort()
    print(f"{q:22s} off mean {statistics.mean(off):6.1f} p50 {off[N // 2]:6.1f} "
          f"p95 {off[int(0.95 * (N - 1))]:6.1f} | on mean {statistics.mean(on):6.1f} "
          f"p50 {on[N // 2]:6.1f} p95 {on[int(0.95 * (N - 1))]:6.1f} | "
          f"mean delta {statistics.mean(on) - statistics.mean(off):+.1f} ms (n={N} pairs)")
