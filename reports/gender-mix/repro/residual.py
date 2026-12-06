"""Which catalogue rows does the title-vs-gender rule flag AFTER the index-load label fix?

For each query gender, rows whose title states the opposite gender (has_gender_text_conflict) and
whose label (after the HYGIENE_GENDER_FIX correction, i.e. what retrieval filters on) still equals
the query gender: these are the rows the label fix cannot reach and the exclusion removes.
Read-only on the catalogue parquet.

Usage:
    ASA_EVAL_INDEX_DIR=<data/processed/unified> python residual.py
"""

from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import pandas as pd  # noqa: E402

from src.catalogue.cleaning import has_gender_text_conflict, is_kids_item  # noqa: E402
from src.refresh.gender_hygiene import resolve_gender_frame  # noqa: E402

df = pd.read_parquet(
    Path(os.environ["ASA_EVAL_INDEX_DIR"]) / "catalogue.parquet",
    columns=["article_id", "prod_name", "product_type_name", "gender", "store"],
)
df["gender_fixed"] = [d.after for d in resolve_gender_frame(df)]
names = df["prod_name"].fillna("")
print(f"catalogue rows {len(df)}")
for q_gender in ("women", "men"):
    flag = pd.Series([has_gender_text_conflict(n, q_gender) for n in names], index=df.index)
    resid = df[flag & (df["gender_fixed"] == q_gender)]
    kids = sum(is_kids_item(n) for n in resid["prod_name"])
    print(f"\n## {q_gender} query: title states the opposite gender, label (after fix) = {q_gender}")
    print(f"rows flagged anywhere {int(flag.sum())}; label-after-fix == {q_gender}: {len(resid)} "
          f"(of which kids-marker rows already dropped by the kids mask: {kids})")
    print("by store:", dict(Counter(resid["store"])))
    print("by product_type:", dict(Counter(resid["product_type_name"]).most_common()))
    for store, g in resid.groupby("store"):
        print(f"-- {store} ({len(g)}), distinct titles {g['prod_name'].nunique()}, first 5:")
        for t in g["prod_name"].drop_duplicates().head(5):
            print(f"     {t}")
