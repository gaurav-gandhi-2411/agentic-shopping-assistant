from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import (  # noqa: E402
    GENERATORS,
    TARGETS,
    norm,
    parse_cli,
    post,
    tag_budget,
    tag_gender,
    tag_hinglish,
)

common.OLLAMA = common.OLLAMA_LOCALHOST  # the first pass used localhost

# usage: process.py --work-dir DIR [topup]   -> dedupe (+ optional topup pool, appended after main in order) + sample + quotas
R1, ARGS = parse_cli("R1 first-pass dedupe and sample: [topup]")
use_topup = len(ARGS) > 0 and ARGS[0] == "topup"
SUFFIX = "_after_topup" if use_topup else ""
COS_T = 0.90

rows: list[dict] = []
files = [R1 / "raw_candidates.jsonl"] + ([R1 / "raw_candidates_topup.jsonl"] if use_topup else [])
for fp in files:
    for ln in fp.read_text(encoding="utf-8").splitlines():
        rows.append(json.loads(ln))
# order: main llama, main qwen, then topup llama, topup qwen (generation order within)
order = {g: i for i, g in enumerate(GENERATORS)}
rows = [r for _, r in sorted(enumerate(rows), key=lambda x: (x[1]["topup"], order[x[1]["generator"]], x[0]))]
for i, r in enumerate(rows):
    r["cand_id"] = f"c{i:04d}"
    r["norm"] = norm(r["query"])
    r["hinglish"] = tag_hinglish(r["query"])
    r["has_budget"], r["budget_inr"] = tag_budget(r["query"])
    r["gender"] = tag_gender(r["query"])
    r["tag_source"] = {"hinglish": "heuristic", "gender": "heuristic", "has_budget": "heuristic", "budget_inr": "heuristic"}

# 1) exact dedupe after normalisation
seen: dict[str, str] = {}
kept: list[dict] = []
dlog: list[dict] = []
n_exact = 0
for r in rows:
    if not r["norm"]:
        dlog.append({"type": "empty", "dropped": r["cand_id"]})
        continue
    if r["norm"] in seen:
        n_exact += 1
        dlog.append({"type": "exact", "dropped": r["cand_id"], "dropped_query": r["query"], "kept": seen[r["norm"]], "cosine": 1.0})
        continue
    seen[r["norm"]] = r["cand_id"]
    kept.append(r)

# 2) semantic dedupe with bge-m3 (cached by normalised text)
cache_p = R1 / "embed_cache.json"
cache: dict[str, list[float]] = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.exists() else {}
need = [r["norm"] for r in kept if r["norm"] not in cache]
for i in range(0, len(need), 64):
    chunk = need[i : i + 64]
    out = post("/api/embed", {"model": "bge-m3:latest", "input": chunk})
    for t, e in zip(chunk, out["embeddings"], strict=True):
        cache[t] = e
cache_p.write_text(json.dumps(cache), encoding="utf-8")
E = np.array([cache[r["norm"]] for r in kept], dtype=np.float64)
E /= np.linalg.norm(E, axis=1, keepdims=True)
final: list[int] = []
n_sem = n_sem_within = n_sem_across = 0
for i, r in enumerate(kept):
    if final:
        sims = E[final] @ E[i]
        j = int(np.argmax(sims))
        if sims[j] >= COS_T:
            k = kept[final[j]]
            n_sem += 1
            same = k["generator"] == r["generator"]
            n_sem_within += same
            n_sem_across += not same
            dlog.append({"type": "semantic", "dropped": r["cand_id"], "dropped_query": r["query"], "dropped_stratum": r["stratum"],
                         "dropped_generator": r["generator"], "kept": k["cand_id"], "kept_query": k["query"],
                         "kept_stratum": k["stratum"], "kept_generator": k["generator"], "cosine": round(float(sims[j]), 4),
                         "within_generator": same})
            continue
    final.append(i)
pool = [kept[i] for i in final]
(R1 / f"dedupe_log{SUFFIX}.jsonl").write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in dlog) + "\n", encoding="utf-8")
(R1 / f"pool{SUFFIX}.jsonl").write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in pool) + "\n", encoding="utf-8")

# 3) stratified sample, seed 42, generators balanced within stratum
rng = random.Random(42)
chosen: list[dict] = []
shortfall: dict[str, int] = {}
for si, (s, t) in enumerate(TARGETS.items()):
    pools = {g: [p for p in pool if p["stratum"] == s and p["generator"] == g] for g in GENERATORS}
    half = t // 2
    quota = {GENERATORS[0]: half + (t % 2 if si % 2 == 0 else 0), GENERATORS[1]: half + (t % 2 if si % 2 == 1 else 0)}
    for g in GENERATORS:  # shortage in one generator is redistributed to the other
        if len(pools[g]) < quota[g]:
            other = GENERATORS[1 - GENERATORS.index(g)]
            quota[other] += quota[g] - len(pools[g])
            quota[g] = len(pools[g])
    for g in GENERATORS:
        take = min(quota[g], len(pools[g]))
        chosen += rng.sample(pools[g], take)
    got = sum(1 for c in chosen if c["stratum"] == s)
    if got < t:
        shortfall[s] = t - got
rng.shuffle(chosen)
for i, c in enumerate(chosen):
    c["id"] = f"r1-{i + 1:03d}"

# 4) quotas
n = len(chosen)
hi = sum(c["hinglish"] for c in chosen) / n
bu = sum(c["has_budget"] for c in chosen) / n
gc = {g: sum(1 for c in chosen if c["gender"] == g) for g in ["women", "men", "kids", "mixed", "unspecified"]}
spec_n = n - gc["unspecified"]
gshare = {"women": gc["women"] / spec_n, "men": gc["men"] / spec_n, "kids_mixed": (gc["kids"] + gc["mixed"]) / spec_n}
quotas = {
    "hinglish_ge_30pct": {"value": hi, "pass": hi >= 0.30},
    "budget_ge_25pct": {"value": bu, "pass": bu >= 0.25},
    "gender_among_specified": {"value": gshare, "counts": gc, "target": {"women": 0.45, "men": 0.40, "kids_mixed": 0.15},
                               "tolerance_pp": 10,
                               "pass": abs(gshare["women"] - 0.45) <= 0.10 and abs(gshare["men"] - 0.40) <= 0.10
                               and abs(gshare["kids_mixed"] - 0.15) <= 0.10},
}
res = {"n_rows": len(rows), "n_exact_dropped": n_exact, "n_semantic_dropped": n_sem, "n_semantic_within_generator": n_sem_within,
       "n_semantic_across_generator": n_sem_across, "pool_size": len(pool), "n_chosen": n, "shortfall": shortfall, "quotas": quotas,
       "pool_per_stratum_generator": {s: {g: sum(1 for p in pool if p["stratum"] == s and p["generator"] == g) for g in GENERATORS} for s in TARGETS}}
(R1 / f"process_result{SUFFIX}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
keys = ["id", "query", "stratum", "generator", "hinglish", "gender", "has_budget", "budget_inr"]
extra = ["tag_source", "gen_hinglish", "gen_gender", "gen_has_budget", "cand_id", "topup"]
(R1 / f"queries{SUFFIX}.jsonl").write_text(
    "\n".join(json.dumps({k: c[k] for k in keys + extra}, ensure_ascii=False) for c in sorted(chosen, key=lambda c: c["id"])) + "\n",
    encoding="utf-8")
print(json.dumps(res, indent=1))
