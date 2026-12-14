"""Retrieval-level offline A/B on the strict-gold pipeline (no LLM, no network, replayed labels).

Arms (public view, default env): base = master behaviour (old kids regex, no bundle veto, retype
and gender fix OFF), then each change alone, then all three. One shared dense/BM25 index; only the
HybridRetriever frame/masks differ per arm. Paired bootstrap 10,000 resamples, seed 42.
"""
import copy
import dataclasses
import math
import os
import re
import sys
from pathlib import Path

REPO = Path(r"C:\Users\gaura\ml-projects\agentic-shopping-assistant-wt-hygiene")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["HYGIENE_RETYPE"] = "0"  # pristine frame: the base retriever must not pre-apply the fixes
os.environ["HYGIENE_GENDER_FIX"] = "0"
import numpy as np
import yaml
import eval_hygiene_ab as ab
from eval_model import _build_components

from src.catalogue import cleaning
from src.catalogue import fashion_allowlist as fa
from src.retrieval.hybrid_search import HybridRetriever

DATA = Path(r"C:\Users\gaura\ml-projects\agentic-shopping-assistant\data\processed\unified")
queries = yaml.safe_load(ab._QUERIES.read_text(encoding="utf-8"))["queries"]
labels = ab._load_labels()
base = _build_components(need_agent=False, data_dir=DATA)["retriever"]
frame = base.catalogue_df.reset_index()
print("rows", len(frame), "queries", len(queries), flush=True)

NEW_KIDS = cleaning._KIDS_MARKER_RE
OLD_KIDS = re.compile(r"\b(junior|juniors|girl|girls|boy|boys|kid|kids)\b", re.IGNORECASE)
AL = fa.load_allowlist()
AL_NOVETO = dataclasses.replace(AL, bundle_vetoes={})

ARMS = {  # kids, veto, gender, retype
    "base": (False, False, False, False),
    "kids": (True, False, False, False),
    "veto": (False, True, False, False),
    "gender": (False, False, True, False),
    "retype": (False, False, False, True),
    "all": (True, True, True, True),
}
counts = {}
tops = {}
for arm, (kids, veto, gender, retype) in ARMS.items():
    cleaning._KIDS_MARKER_RE = NEW_KIDS if kids else OLD_KIDS
    fa.load_allowlist = (lambda: AL) if veto else (lambda: AL_NOVETO)
    fa._classify_cached.cache_clear()
    os.environ["HYGIENE_GENDER_FIX"] = "1" if gender else "0"
    os.environ["HYGIENE_RETYPE"] = "1" if retype else "0"
    r = HybridRetriever(base.dense, base.sparse, frame.copy(), copy.deepcopy(base.config))
    rows = ab.strict_rows(r, queries, labels)
    counts[arm] = ab._per_query_counts(rows)
    tops[arm] = [[t["article_id"] for t in x["top"]] for x in rows]
    print(arm, "done", flush=True)

n = len(queries)
print(f"n queries = {n}")
for arm in ARMS:
    c = counts[arm]
    print(f"{arm:7s} nDCG@5(unlabelled=0) {ab._ndcg5(c):.4f}  P@5 {ab._p5(c):.4f}  "
          f"unlabelled {int(c[:,2].sum())}  queries changed vs base "
          f"{sum(1 for a, b in zip(tops[arm], tops['base']) if a != b)}")
rng = np.random.default_rng(42)
idx = rng.integers(0, n, (10000, n))
for arm in ARMS:
    if arm == "base":
        continue
    for name, stat in (("nDCG@5", ab._ndcg5), ("P@5", ab._p5)):
        d = np.array([stat(counts[arm][i]) - stat(counts["base"][i]) for i in idx])
        print(f"{arm:7s} {name:7s} paired diff {stat(counts[arm]) - stat(counts['base']):+.4f} "
              f"CI95 [{np.nanpercentile(d, 2.5):+.4f}, {np.nanpercentile(d, 97.5):+.4f}] n={n}")
