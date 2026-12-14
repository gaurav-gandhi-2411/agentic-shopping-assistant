"""Offline before/after of the gender mix in the top 5 of plain search (no LLM, no network).

Runs the real `search_node` (src.agents.graph.build_graph) over the real local index with an LLM
stub whose replies are not numbers, so the reranker falls back to retrieval order (the same
deterministic fallback production uses on a failed call). The live LLM's picks are NOT modelled:
what it ranks into its 8 picks decides how thin a gender is in the window, so live numbers can
differ; this measures the post-processing step, not the model.

Arms (kill switches, read per call, one shared retriever):
  before  GENDER_MIX=0 GENDER_TEXT_CONFLICT=0   (== master behaviour)
  after   both on (default)
plus a floor-ratio sensitivity sweep on the GENDER_MIX arm.

Usage:
    ASA_EVAL_INDEX_DIR=<data/processed/unified> ENCODER_BACKEND=torch python measure.py
"""

from __future__ import annotations

import os
import statistics
import sys
import time
from collections.abc import Iterator
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("ENCODER_BACKEND", "torch")

from eval_model import _build_components  # noqa: E402

from src.agents import search_postprocess as pp  # noqa: E402
from src.agents.graph import build_graph  # noqa: E402
from src.memory.conversation import ConversationMemory  # noqa: E402

DATA = Path(os.environ["ASA_EVAL_INDEX_DIR"])

LIVE_GATE = [
    "Sangeet outfit under ₹3,000", "Haldi kurta set", "Wedding guest saree",
    "Office wear under ₹1,500", "Men's kurta for a wedding", "sherwani for groom",
    "lehenga for sangeet", "men's blazer for the office",
]
GENDER_FREE = [
    "Sangeet outfit under ₹3,000", "Haldi kurta set", "Wedding guest saree",
    "Office wear under ₹1,500", "lehenga for sangeet", "kurta set", "festive kurta under ₹2,000",
    "cotton shirt", "casual jacket", "party wear outfit", "ethnic wear for diwali",
    "mehendi outfit", "formal shirt for work", "denim jacket", "linen shirt", "silk kurta",
    "blazer for office", "something for a wedding", "traditional wear for puja", "nehru jacket",
    "pyjama set", "printed kurta under ₹1,500", "yellow kurta", "black blazer", "co-ord set",
    "casual shirt under ₹1,000", "festive outfit under ₹5,000", "navy blue kurta", "palazzo set",
    "bandhgala for a reception", "cotton kurta for summer", "outfit for a family function",
    "white shirt", "kurta for diwali", "dupatta set", "haldi outfit",
]
GENDERED = [
    "Men's kurta for a wedding", "sherwani for groom", "men's blazer for the office",
    "kurta for women", "women's saree for a wedding", "dupatta for women", "men's shirt",
    "women's office wear under ₹1,500", "lehenga for bride", "men's kurta pyjama set",
]


class _StubLLM:
    def generate(self, prompt: str, system: str | None = None, **kw: object) -> str:
        return "Here are some options."

    def generate_stream(self, prompt: str, system: str | None = None, **kw: object) -> Iterator[str]:
        yield "Here are some options."

    def chat(self, messages: list[dict], **kw: object) -> str:
        return "Here are some options."

    def chat_stream(self, messages: list[dict], **kw: object) -> Iterator[str]:
        yield "Here are some options."


comp = _build_components(need_agent=False, data_dir=DATA)
retriever, cat, config = comp["retriever"], comp["catalogue_df"], comp["config"]
llm = _StubLLM()
agent = build_graph(retriever, cat, llm, config, streaming_mode=False)


def run(query: str) -> dict:
    state = {
        "messages": [{"role": "user", "content": query}], "user_query": query,
        "current_plan": None, "tool_calls": [], "retrieved_items": [], "filters": {},
        "final_answer": None, "iteration": 0, "new_items_this_turn": False,
        "out_of_catalogue": False, "excluded_colours": None, "anchor_article_id": None,
        "anchor_is_owned": False, "outfit_rationale": None, "outfit_variants": None,
        "_memory": ConversationMemory(llm, config),
    }
    return agent.invoke(state)


def arm(queries: list[str], mix: str, conflict: str, floor: float | None = None) -> dict[str, dict]:
    os.environ["GENDER_MIX"] = mix
    os.environ["GENDER_TEXT_CONFLICT"] = conflict
    if floor is not None:
        pp.select_results.__kwdefaults__["mix_floor_ratio"] = floor  # type: ignore[index]
    out = {}
    for q in queries:
        res = run(q)
        items = res["retrieved_items"]
        out[q] = {
            "items": items,
            "g": "".join({"men": "M", "women": "W"}.get(i.get("gender"), "U") for i in items),
            "refine": bool(res.get("gender_refine")),
        }
    return out


def minority(g: str) -> int:
    return min(g.count("M"), g.count("W"))


def line(i: dict) -> str:
    return (f"{i.get('gender', '?'):6s} {str(i.get('store')):13s} {str(i.get('price_inr')):>9s} "
            f"[{i.get('product_type')}] {str(i.get('prod_name'))[:72]}")


before = arm(GENDER_FREE, "0", "0")
after = arm(GENDER_FREE, "1", "1")

print("== gate 3: gender mix of the top 5, gender-free queries (M men, W women, U unisex/other) ==")
print(f"n gender-free queries = {len(GENDER_FREE)}; arm before = GENDER_MIX=0 GENDER_TEXT_CONFLICT=0;"
      " after = defaults")
print(f"{'query':42s} {'before':7s} {'after':7s} refine  changed")
changed = []
for q in GENDER_FREE:
    b, a = before[q], after[q]
    ids_changed = [i["article_id"] for i in b["items"]] != [i["article_id"] for i in a["items"]]
    if ids_changed:
        changed.append(q)
    tag = "*" if q in LIVE_GATE else " "
    print(f"{tag}{q:41s} {b['g']:7s} {a['g']:7s} {str(a['refine']):6s}  {ids_changed}")
both = [q for q in GENDER_FREE if after[q]["refine"] or before[q]["refine"]]
print(f"\n* = one of the 8 live-gate queries. queries where both genders are in the candidate pool "
      f"(refine control shown): {len(both)}")
for name, arm_ in (("before", before), ("after", after)):
    mins = [minority(arm_[q]["g"]) for q in GENDER_FREE]
    sel = [minority(arm_[q]["g"]) for q in both]
    print(f"{name:6s} minority-gender cards in top 5 (mean over all {len(GENDER_FREE)}): "
          f"{statistics.mean(mins):.2f}; over the {len(both)} both-gender queries: "
          f"{statistics.mean(sel):.2f}; queries with >=2 of each gender: "
          f"{sum(m >= 2 for m in sel)}/{len(both)}; with only one gender in top 5: "
          f"{sum(m == 0 for m in mins)}/{len(GENDER_FREE)}")
print(f"queries whose top 5 changed: {len(changed)}/{len(GENDER_FREE)}")

print("\n== 30-row title sample, changed queries (before -> after) ==")
shown = 0
for q in changed:
    if shown >= 30:
        break
    print(f"\n### {q!r}  before={before[q]['g']} after={after[q]['g']}")
    for tag, arm_ in (("BEFORE", before), ("AFTER ", after)):
        for i in arm_[q]["items"]:
            if shown >= 30 and tag == "AFTER ":
                break
            print(f"  {tag} {line(i)}")
            shown += 1

print("\n== regression: queries that state a gender (part B must not touch them) ==")
g_before = arm(GENDERED, "0", "0")
g_mixonly = arm(GENDERED, "1", "0")
g_after = arm(GENDERED, "1", "1")
for q in GENDERED:
    ids = lambda r: [i["article_id"] for i in r[q]["items"]]  # noqa: E731
    print(f"{q:38s} before={g_before[q]['g']:6s} mix_only_same={ids(g_mixonly) == ids(g_before)} "
          f"after={g_after[q]['g']:6s} after_same={ids(g_after) == ids(g_before)}")
    if ids(g_after) != ids(g_before):
        for tag, arm_ in (("BEFORE", g_before), ("AFTER ", g_after)):
            for i in arm_[q]["items"]:
                print(f"    {tag} {line(i)}")

print("\n== floor-ratio sensitivity (GENDER_MIX on, text-conflict on) ==")
print(f"{'floor':6s} changed  both-gender queries with >=2 of each  mean minority (all)")
for f in (0.0, 0.20, 0.25, 0.30, 0.40, 0.50, 0.70):
    r = arm(GENDER_FREE, "1", "1", floor=f)
    sel = [minority(r[q]["g"]) for q in both]
    chg = sum(
        [i["article_id"] for i in r[q]["items"]] != [i["article_id"] for i in before[q]["items"]]
        for q in GENDER_FREE
    )
    print(f"{f:<6.2f} {chg:7d}  {sum(m >= 2 for m in sel):>3d}/{len(both):<3d}"
          f"                          "
          f"{statistics.mean(minority(r[q]['g']) for q in GENDER_FREE):.2f}")
pp.select_results.__kwdefaults__["mix_floor_ratio"] = pp.MIX_FLOOR_RATIO  # type: ignore[index]

print("\n== gate 4: latency of the added steps ==")
os.environ["GENDER_MIX"] = "1"
os.environ["GENDER_TEXT_CONFLICT"] = "1"
ranked = [
    {"article_id": f"a{i}", "store": f"s{i}", "prod_name": f"Kurta {i}", "display_name": f"Kurta {i}",
     "price_inr": 1000.0 + i, "gender": "men" if i < 14 else "women", "colour": f"C{i}",
     "product_type": "kurta", "score": 1.0 - 0.03 * i, "image_url": None}
    for i in range(20)
]


def bench(fn, n: int) -> tuple[float, float]:
    xs = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        xs.append((time.perf_counter() - t0) * 1e3)
    xs.sort()
    return statistics.mean(xs), xs[int(0.95 * (n - 1))]


for label, kw in (("select_results mix OFF", {}), ("select_results mix ON ", {"min_per_gender": 2})):
    m, p95 = bench(
        lambda kw=kw: pp.select_results(
            ranked, 5, interleave_genders=True, mix_window=8, **kw
        ),
        2000,
    )
    print(f"{label}: mean {m:.3f} ms  p95 {p95:.3f} ms  (20 cards, 2000 runs)")
for q, f in (("kurta for women", {"gender": "women"}), ("men's shirt", {"gender": "men"})):
    for sw in ("0", "1"):
        os.environ["GENDER_TEXT_CONFLICT"] = sw
        m, p95 = bench(
            lambda q=q, f=f: retriever.search(q, top_k=20, filters=f, exclude_gender_conflict=True), 25
        )
        print(f"retriever.search {q!r} text-conflict={'on ' if sw == '1' else 'off'}: "
              f"mean {m:.1f} ms  p95 {p95:.1f} ms  (25 runs, warm)")
import json  # noqa: E402

from src.catalogue.cleaning import gender_text_conflict_mask  # noqa: E402

t0 = time.perf_counter()
masks = {g: gender_text_conflict_mask(retriever.catalogue_df["prod_name"], g) for g in ("women", "men")}
print(f"index-load mask build (both genders, {len(retriever.catalogue_df)} rows): "
      f"{(time.perf_counter() - t0) * 1e3:.0f} ms; rows flagged women-query "
      f"{int(masks['women'].sum())} men-query {int(masks['men'].sum())}")
print(json.dumps({"note": "rows flagged are catalogue-wide, before the gender label filter"}))
