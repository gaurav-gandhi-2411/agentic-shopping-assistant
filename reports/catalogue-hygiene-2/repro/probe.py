"""Sensitivity probe: base (master behaviour) vs all three changes on queries that exercise them."""
import copy
import dataclasses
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
from eval_model import _build_components

from src.catalogue import cleaning
from src.catalogue import fashion_allowlist as fa
from src.catalogue.cleaning import has_gender_text_conflict, is_kids_item
from src.retrieval.hybrid_search import HybridRetriever

DATA = Path(r"C:\Users\gaura\ml-projects\agentic-shopping-assistant\data\processed\unified")
base = _build_components(need_agent=False, data_dir=DATA)["retriever"]
frame = base.catalogue_df.reset_index()
NEW = cleaning._KIDS_MARKER_RE
OLD = re.compile(r"\b(junior|juniors|girl|girls|boy|boys|kid|kids)\b", re.IGNORECASE)
AL = fa.load_allowlist()
AL0 = dataclasses.replace(AL, bundle_vetoes={})
QUERIES = [
    ("child running shoes", None), ("kids sneakers", None), ("school shoes", None),
    ("suit set with dupatta", "women"), ("anarkali suit", "women"), ("kurta and dupatta set", "women"),
    ("dupatta", "women"), ("banarasi dupatta", "women"), ("phulkari dupatta", "women"),
    ("rakhi for brother", None), ("rakhi with mug", None), ("rakhi bottle", None),
    ("men's kurta", "men"), ("men's kurta pyjama set", "men"), ("women's kurta", "women"),
    ("kurta set", "women"), ("men's sherwani", "men"), ("indo western men", "men"),
]


def run(all_on: bool):
    cleaning._KIDS_MARKER_RE = NEW if all_on else OLD
    fa.load_allowlist = (lambda: AL) if all_on else (lambda: AL0)
    fa._classify_cached.cache_clear()
    os.environ["HYGIENE_GENDER_FIX"] = "1" if all_on else "0"
    os.environ["HYGIENE_RETYPE"] = "1" if all_on else "0"
    r = HybridRetriever(base.dense, base.sparse, frame.copy(), copy.deepcopy(base.config))
    out = {}
    for q, g in QUERIES:
        res = r.search(q, top_k=10, filters={"gender": g} if g else None)
        out[q] = res
    return out


A = run(False)
B = run(True)
for q, g in QUERIES:
    print(f"\n### {q!r} gender={g}")
    for tag, R in (("base", A), ("new ", B)):
        items = R[q][:6]
        conflicts = sum(1 for i in R[q] if g and has_gender_text_conflict(i["prod_name"], g))
        kids = sum(1 for i in R[q] if is_kids_item(i["prod_name"]))
        print(f"  {tag} (n={len(R[q])}, name-conflict={conflicts}, kids={kids}):")
        for i in items:
            print(f"     {i['store']:12s} {i['gender']:7s} [{i['product_type']}] {i['prod_name'][:80]}")
