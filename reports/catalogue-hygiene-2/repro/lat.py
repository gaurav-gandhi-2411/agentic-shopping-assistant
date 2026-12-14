"""Cold index-load cost of each classification pass over the 112,425-row local index."""
import logging
import sys
import time
import types
from pathlib import Path

REPO = Path(r"C:\Users\gaura\ml-projects\agentic-shopping-assistant-wt-hygiene")
sys.path.insert(0, str(REPO))
import pandas as pd

from src.catalogue.cleaning import is_kids_item
from src.catalogue.fashion_allowlist import fashion_verdicts
from src.retrieval.hybrid_search import HybridRetriever

logging.disable(logging.CRITICAL)
df = pd.read_parquet(
    r"C:\Users\gaura\ml-projects\agentic-shopping-assistant\data\processed\unified\catalogue.parquet"
).set_index("article_id")
print("rows", len(df))


def timed(label, fn):
    t = time.perf_counter()
    fn()
    ms = (time.perf_counter() - t) * 1000
    print(f"{label}: {ms:.0f} ms")
    return ms


names = df["prod_name"].fillna("")
descs = df["detail_desc"].fillna("")
a = timed("kids mask (existing)", lambda: [is_kids_item(n, d) for n, d in zip(names, descs, strict=True)])
b = timed("allowlist fashion_verdicts (existing)", lambda: fashion_verdicts(df))
stub = types.SimpleNamespace(catalogue_df=df.copy(), _orig_cols={}, _fixed_cols={},
                             _hygiene_on={"retype": False, "gender": False})
c = timed("retype + gender scan (new, _init_hygiene_corrections)",
          lambda: HybridRetriever._init_hygiene_corrections(stub))
d = timed("column swap incl. facets (new, _sync_hygiene on)",
          lambda: HybridRetriever._sync_hygiene(stub, True, True))
print(f"existing {a + b:.0f} ms, new {c + d:.0f} ms, new/existing {100 * (c + d) / (a + b):.1f}%")
