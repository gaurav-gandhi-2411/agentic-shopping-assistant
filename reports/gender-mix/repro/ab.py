"""Retrieval-level offline A/B of the plain-search gender text-conflict exclusion (no LLM, no network).

Same method as reports/catalogue-hygiene-2/repro/ab2.py: scripts/eval_hygiene_ab.py's strict-gold
pipeline mirror (eval_strict._retrieve_pipeline -> search_catalogue -> HybridRetriever.search),
labels replayed from eval/fixtures/strict_gold_labels.yaml, one shared retriever, paired bootstrap
10,000 resamples, seed 42. Arms differ only by the kill switch GENDER_TEXT_CONFLICT (read per call).

All 100 strict-gold queries state a gender and the mirror has no result-selection step, so this
measures part A only; part B (gender-free queries) cannot move these numbers by construction.

Usage (read-only on the index):
    ASA_EVAL_INDEX_DIR=<data/processed/unified> ENCODER_BACKEND=torch python ab.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("ENCODER_BACKEND", "torch")

import eval_hygiene_ab as ab  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from eval_model import _build_components  # noqa: E402

DATA = Path(os.environ["ASA_EVAL_INDEX_DIR"])
queries = yaml.safe_load(ab._QUERIES.read_text(encoding="utf-8"))["queries"]
labels = ab._load_labels()
retriever = _build_components(need_agent=False, data_dir=DATA)["retriever"]
print("rows", len(retriever.catalogue_df), "queries", len(queries), flush=True)

ARMS = {"base": "0", "conflict": "1"}
counts: dict[str, np.ndarray] = {}
tops: dict[str, list[list[str]]] = {}
rows_by_arm: dict[str, list[dict]] = {}
for arm, switch in ARMS.items():
    os.environ["GENDER_TEXT_CONFLICT"] = switch
    rows = ab.strict_rows(retriever, queries, labels)
    rows_by_arm[arm] = rows
    counts[arm] = ab._per_query_counts(rows)
    tops[arm] = [[t["article_id"] for t in x["top"]] for x in rows]

n = len(queries)
changed = [i for i in range(n) if tops["conflict"][i] != tops["base"][i]]
print(f"n queries = {n}; queries whose top-5 changed: {len(changed)}")
for arm in ARMS:
    c = counts[arm]
    print(f"{arm:9s} nDCG@5(unlabelled=0) {ab._ndcg5(c):.4f}  P@5 {ab._p5(c):.4f}  "
          f"unlabelled {int(c[:, 2].sum())}")
rng = np.random.default_rng(42)
idx = rng.integers(0, n, (10000, n))
for name, stat in (("nDCG@5", ab._ndcg5), ("P@5", ab._p5)):
    d = np.array([stat(counts["conflict"][i]) - stat(counts["base"][i]) for i in idx])
    print(f"conflict {name:7s} paired diff {stat(counts['conflict']) - stat(counts['base']):+.4f} "
          f"CI95 [{np.nanpercentile(d, 2.5):+.4f}, {np.nanpercentile(d, 97.5):+.4f}] n={n}")
print("\nchanged queries (base top-5 -> conflict top-5, new items only):")
for i in changed:
    base_ids = set(tops["base"][i])
    new = [t for t in rows_by_arm["conflict"][i]["top"] if t["article_id"] not in base_ids]
    gone = [t for t in rows_by_arm["base"][i]["top"] if t["article_id"] not in set(tops["conflict"][i])]
    q = queries[i]
    print(f"- {q['id']} {q['query']!r} ({q['gender']})")
    for t in gone:
        print(f"    - {t['store']:10s} label={t['label']} {t['name'][:70]}")
    for t in new:
        print(f"    + {t['store']:10s} label={t['label']} {t['name'][:70]}")
