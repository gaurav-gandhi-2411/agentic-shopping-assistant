"""Offline A/B (no LLM, replayed rerank cache): master behaviour vs each change vs all three.

Same harness as evals/retrieval/plain_search_guard.py (60 stage-2 pools, 53 with defined nDCG@5,
paired bootstrap 10,000 resamples seed 42). Arms toggle the change under test by patching the
module state; pool items get the index-load corrections (gender, product_type) applied by
article_id from the local catalogue, which is what HybridRetriever would have served.
"""
import dataclasses
import math
import re
import sys

REPO = r"C:\Users\gaura\ml-projects\agentic-shopping-assistant-wt-hygiene"
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + r"\scripts")
sys.path.insert(0, REPO + r"\evals\retrieval")
import pandas as pd
import plain_search_guard as g
import rerank_gate as rg
from src.agents import search_postprocess as pp
from src.agents.reranker import ASK_N, rerank_ranked
from src.catalogue import cleaning
from src.catalogue import fashion_allowlist as fa
from src.catalogue.hygiene import retype_dupatta
from src.refresh.gender_hygiene import CORRECTED, resolve_gender_frame

g.MIX_WINDOW = ASK_N
cat = pd.read_parquet(
    r"C:\Users\gaura\ml-projects\agentic-shopping-assistant\data\processed\unified\catalogue.parquet",
    columns=["article_id", "prod_name", "store", "gender", "product_type_name"],
)
dec = resolve_gender_frame(cat)
fixed_gender = {
    str(a): d.after for a, d in zip(cat.article_id, dec, strict=True) if d.outcome == CORRECTED
}
fixed_type = {}
for a, p, n in zip(cat.article_id, cat.product_type_name, cat.prod_name, strict=True):
    if isinstance(p, str) and p.lower() == "dupatta":
        t = retype_dupatta(p, n)
        if t:
            fixed_type[str(a)] = t
print("index corrections: gender", len(fixed_gender), "retype", len(fixed_type))

NEW_KIDS = cleaning._KIDS_MARKER_RE
OLD_KIDS = re.compile(r"\b(junior|juniors|girl|girls|boy|boys|kid|kids)\b", re.IGNORECASE)
AL = fa.load_allowlist()
AL_NOVETO = dataclasses.replace(AL, bundle_vetoes={})


def configure(kids: bool, veto: bool) -> None:
    cleaning._KIDS_MARKER_RE = NEW_KIDS if kids else OLD_KIDS
    fa.load_allowlist = (lambda: AL) if veto else (lambda: AL_NOVETO)
    fa._classify_cached.cache_clear()


def transform(items, gender: bool, retype: bool):
    out = []
    for it in items:
        it = dict(it)
        a = str(it.get("article_id"))
        if gender and a in fixed_gender:
            it["gender"] = fixed_gender[a]
        if retype and a in fixed_type:
            it["product_type"] = fixed_type[a]
        out.append(it)
    return out


ARMS = {
    "base": (False, False, False, False),
    "kids": (True, False, False, False),
    "veto": (False, True, False, False),
    "gender": (False, False, True, False),
    "retype": (False, False, False, True),
    "all": (True, True, True, True),
}
consensus = rg.load_consensus(g.RUN_DIR)
replay = rg.ReplayEvalCache(g.EVAL_CACHE)
res = {k: {} for k in ARMS}
changed = {k: 0 for k in ARMS}
base_ids = {}
for case in rg.load_pools(g.POOLS):
    qid, text, pool = str(case["id"]), str(case["text"]), case["items"]
    replay.query_id = qid
    shown, rest = rerank_ranked(text, list(pool), replay, top_k=g.TOP_K, allow_fallback=False)
    labels = consensus.get(qid, {})
    if not labels:
        continue
    for arm, (kids, veto, gender, retype) in ARMS.items():
        configure(kids, veto)
        sh, rs = transform(shown, gender, retype), transform(rest, gender, retype)
        new, _rep, _f = g.process(text, sh, rs)
        ids = [i["article_id"] for i in new]
        res[arm][qid] = g.ndcg_unlabelled_zero(ids, labels)
        if arm == "base":
            base_ids[qid] = ids
        elif ids != base_ids[qid]:
            changed[arm] += 1
configure(True, True)
qids = [q for q in res["base"] if not math.isnan(res["base"][q])]
print("n queries with defined nDCG@5:", len(qids))
print("base mean nDCG@5:", round(sum(res["base"][q] for q in qids) / len(qids), 4))
for arm in ARMS:
    if arm == "base":
        continue
    d = [res[arm][q] - res["base"][q] for q in qids]
    m, lo, hi = rg.bootstrap_mean_ci(d)
    print(f"{arm:7s} mean {sum(res[arm][q] for q in qids)/len(qids):.4f} paired diff {m:+.4f} "
          f"CI95 [{lo:+.4f}, {hi:+.4f}] n={len(d)} queries_with_changed_top5={changed[arm]}")
