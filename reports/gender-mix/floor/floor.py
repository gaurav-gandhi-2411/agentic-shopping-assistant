from __future__ import annotations
import json, os, sys, statistics
from pathlib import Path
from collections.abc import Iterator

REPO = Path(r"C:\Users\gaura\ml-projects\agentic-shopping-assistant-wt-floor")
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts"))
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ["ENCODER_BACKEND"] = "torch"
import eval_hygiene_ab as ab
import numpy as np, yaml
from eval_model import _build_components
from src.agents import search_postprocess as pp
from src.agents.graph import build_graph
from src.memory.conversation import ConversationMemory

DATA = Path(os.environ["ASA_EVAL_INDEX_DIR"])
OUT = REPO / "reports" / "gender-mix" / "floor"; OUT.mkdir(parents=True, exist_ok=True)
G36 = [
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
EXTRA30 = [
    "silver earrings", "gold necklace set", "leather handbag", "sling bag", "analog watch",
    "sunglasses", "leather belt", "silk scarf", "bangles set", "oxidised jhumkas",
    "white sneakers", "block heel sandals", "formal leather shoes", "running shoes", "kolhapuri chappals",
    "party wear dress", "denim jeans", "cotton t-shirt", "hoodie for winter", "track pants",
    "bridal lehenga", "anarkali suit", "sherwani set", "Banarasi silk dupatta", "pathani suit",
    "outfit for a beach vacation", "cocktail party outfit", "interview outfit", "gym wear", "college fest outfit",
]
class L:
    def generate(self,*a,**k): return "Here are some options."
    def generate_stream(self,*a,**k) -> Iterator[str]: yield "Here are some options."
    def chat(self,*a,**k): return "Here are some options."
    def chat_stream(self,*a,**k) -> Iterator[str]: yield "Here are some options."

comp = _build_components(need_agent=False, data_dir=DATA)
retriever, cat, config = comp["retriever"], comp["catalogue_df"], comp["config"]
llm = L(); agent = build_graph(retriever, cat, llm, config, streaming_mode=False)

def run(q):
    st = {"messages":[{"role":"user","content":q}],"user_query":q,"current_plan":None,"tool_calls":[],
          "retrieved_items":[],"filters":{},"final_answer":None,"iteration":0,"new_items_this_turn":False,
          "out_of_catalogue":False,"excluded_colours":None,"anchor_article_id":None,"anchor_is_owned":False,
          "outfit_rationale":None,"outfit_variants":None,"_memory":ConversationMemory(llm, config)}
    return agent.invoke(st)

def arm(qs, mix, floor):
    os.environ["GENDER_MIX"] = mix; os.environ["GENDER_TEXT_CONFLICT"] = "1"
    pp.select_results.__kwdefaults__["mix_floor_ratio"] = floor
    out = {}
    for q in qs:
        r = run(q); it = r["retrieved_items"]
        out[q] = {"refine": bool(r.get("gender_refine")),
                  "g": "".join({"men":"M","women":"W"}.get(i.get("gender"),"U") for i in it),
                  "top": [{"id": i["article_id"], "g": i.get("gender"), "store": i.get("store"),
                           "title": str(i.get("prod_name"))[:90]} for i in it]}
    return out

# ---- A: strict-gold nDCG/P@5 (retrieval mirror, no selection step) ----
queries = yaml.safe_load(ab._QUERIES.read_text(encoding="utf-8"))["queries"]
labels = ab._load_labels(); n = len(queries)
os.environ["GENDER_TEXT_CONFLICT"] = "1"
counts = {}
for name, mix, fl in (("master_nomix", "0", 0.30), ("floor030", "1", 0.30), ("floor020", "1", 0.20)):
    os.environ["GENDER_MIX"] = mix; pp.select_results.__kwdefaults__["mix_floor_ratio"] = fl
    counts[name] = ab._per_query_counts(ab.strict_rows(retriever, queries, labels))
rng = np.random.default_rng(42); idx = rng.integers(0, n, (10000, n))
lines = [f"n queries = {n} (all state a gender; part B cannot change them by construction)"]
for a, c in counts.items():
    lines.append(f"{a:13s} nDCG@5 {ab._ndcg5(c):.4f}  P@5 {ab._p5(c):.4f}")
for a in ("floor030", "floor020"):
    for nm, st in (("nDCG@5", ab._ndcg5), ("P@5", ab._p5)):
        d = np.array([st(counts[a][i]) - st(counts["master_nomix"][i]) for i in idx])
        lines.append(f"{a} {nm:7s} diff vs master(GENDER_MIX=0) {st(counts[a]) - st(counts['master_nomix']):+.4f} "
                     f"CI95 [{np.percentile(d,2.5):+.4f}, {np.percentile(d,97.5):+.4f}] n={n}")
lines.append("per-query counts identical 0.20 vs 0.30: " + str(bool((counts['floor020'] == counts['floor030']).all())))
lines.append("per-query counts identical mix vs master: " + str(bool((counts['floor030'] == counts['master_nomix']).all())))
(OUT / "strict_ab.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines), flush=True)

# ---- B: gender-free ----
ALL = G36 + EXTRA30
before = arm(ALL, "0", 0.30)
arms = {f: arm(ALL, "1", f) for f in (0.20, 0.25, 0.30)}
both = [q for q in G36 if arms[0.30][q]["refine"] or before[q]["refine"]]
mn = lambda g: min(g.count("M"), g.count("W"))
sw = [f"36-query set: both-gender queries n={len(both)}"]
for nm, a in (("before(GENDER_MIX=0)", before), *[(f"floor {f:.2f}", arms[f]) for f in arms]):
    sw.append(f"{nm:22s} >=2 of each: {sum(mn(a[q]['g'])>=2 for q in both)}/{len(both)}  "
              f"mean minority(all 36) {statistics.mean(mn(a[q]['g']) for q in G36):.2f}")
sw.append("pools with both genders among the 30 extras (refine): " +
          str(sum(arms[0.30][q]["refine"] or before[q]["refine"] for q in EXTRA30)))
(OUT / "sweep.txt").write_text("\n".join(sw) + "\n", encoding="utf-8")
print("\n".join(sw), flush=True)
diff = {}
for q in ALL:
    a, b = arms[0.30][q], arms[0.20][q]
    if [t["id"] for t in a["top"]] != [t["id"] for t in b["top"]]:
        ids30 = {t["id"] for t in a["top"]}; ids20 = {t["id"] for t in b["top"]}
        diff[q] = {"g030": a["g"], "g020": b["g"], "only030": [t for t in a["top"] if t["id"] not in ids20],
                   "only020": [t for t in b["top"] if t["id"] not in ids30],
                   "top030": a["top"], "top020": b["top"]}
(OUT / "differing_queries.json").write_text(json.dumps(diff, ensure_ascii=False, indent=1), encoding="utf-8")
print("queries total", len(ALL), "differing 0.20 vs 0.30:", len(diff))
for q, d in diff.items():
    print(f"\n### {q!r} 0.30={d['g030']} 0.20={d['g020']}")
    for t in d["only030"]: print("   only@0.30:", t["g"], t["store"], t["title"])
    for t in d["only020"]: print("   only@0.20:", t["g"], t["store"], t["title"])
