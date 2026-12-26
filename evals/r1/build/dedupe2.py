from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    GENERATORS,
    norm,
    parse_cli,
    post,
    tag_budget,
    tag_gender,
    tag_hinglish,
)

R1, _ = parse_cli("R1 dedupe of the top-up-2 candidates")
IN = R1 / "in"

# Dedupe the top-up-2 candidates against the whole existing pool (822) and within themselves.
# Same method as r1/process.py: exact on normalised text, then bge-m3 cosine >= 0.90 (greedy, generation order).
COS_T = 0.90
pool = [json.loads(x) for x in (IN / "pool_after_topup.jsonl").read_text(encoding="utf-8").splitlines()]
rows = [json.loads(x) for x in (R1 / "raw_candidates_topup2.jsonl").read_text(encoding="utf-8").splitlines()]
order = {g: i for i, g in enumerate(GENERATORS)}
rows = [r for _, r in sorted(enumerate(rows), key=lambda x: (x[1]["tag"], order[x[1]["generator"]], x[0]))]
for i, r in enumerate(rows):
    r["cand_id"] = f"w{i:04d}"
    r["norm"] = norm(r["query"])
    r["hinglish"] = tag_hinglish(r["query"])
    r["has_budget"], r["budget_inr"] = tag_budget(r["query"])
    r["gender"] = tag_gender(r["query"])
    r["tag_source"] = {"hinglish": "heuristic", "gender": "heuristic", "has_budget": "heuristic", "budget_inr": "heuristic"}

seen = {p["norm"]: p["cand_id"] for p in pool}
dlog: list[dict] = []
kept: list[dict] = []
n_exact = n_empty = 0
for r in rows:
    if not r["norm"]:
        n_empty += 1
        dlog.append({"type": "empty", "dropped": r["cand_id"]})
        continue
    if r["norm"] in seen:
        n_exact += 1
        dlog.append({"type": "exact", "dropped": r["cand_id"], "dropped_query": r["query"], "kept": seen[r["norm"]],
                     "against": "pool" if seen[r["norm"]].startswith("c") else "new", "cosine": 1.0})
        continue
    seen[r["norm"]] = r["cand_id"]
    kept.append(r)

cache_p = IN / "embed_cache.json"
cache: dict[str, list[float]] = json.loads(cache_p.read_text(encoding="utf-8"))
need = [r["norm"] for r in kept if r["norm"] not in cache]
for i in range(0, len(need), 64):
    chunk = need[i : i + 64]
    out = post("/api/embed", {"model": "bge-m3:latest", "input": chunk})
    for t, e in zip(chunk, out["embeddings"], strict=True):
        cache[t] = e
(R1 / "embed_cache2.json").write_text(json.dumps(cache), encoding="utf-8")


def unit(a: list[list[float]]) -> np.ndarray:
    m = np.array(a, dtype=np.float64)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


P = unit([cache[p["norm"]] for p in pool])
accepted: list[dict] = []
A: list[np.ndarray] = []
n_sem_pool = n_sem_new = 0
for r in kept:
    v = unit([cache[r["norm"]]])[0]
    s_pool = P @ v
    jp = int(np.argmax(s_pool))
    best, tgt, kind = float(s_pool[jp]), pool[jp], "pool"
    if A:
        s_new = np.array(A) @ v
        jn = int(np.argmax(s_new))
        if float(s_new[jn]) > best:
            best, tgt, kind = float(s_new[jn]), accepted[jn], "new"
    if best >= COS_T:
        n_sem_pool += kind == "pool"
        n_sem_new += kind == "new"
        dlog.append({"type": "semantic", "dropped": r["cand_id"], "dropped_query": r["query"], "dropped_stratum": r["stratum"],
                     "dropped_generator": r["generator"], "kept": tgt["cand_id"], "kept_query": tgt["query"],
                     "kept_stratum": tgt["stratum"], "kept_generator": tgt["generator"], "cosine": round(best, 4), "against": kind})
        continue
    accepted.append(r)
    A.append(v)

(R1 / "dedupe_log_topup2.jsonl").write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in dlog) + "\n", encoding="utf-8")
(R1 / "pool_topup2_new.jsonl").write_text("\n".join(json.dumps(a, ensure_ascii=False) for a in accepted) + "\n", encoding="utf-8")
res = {"raw_rows": len(rows), "empty": n_empty, "exact_dropped": n_exact, "semantic_dropped_vs_existing_pool": n_sem_pool,
       "semantic_dropped_within_new": n_sem_new, "new_candidates_kept": len(accepted),
       "existing_pool": len(pool), "combined_pool": len(pool) + len(accepted),
       "new_per_stratum": {s: sum(1 for a in accepted if a["stratum"] == s) for s in sorted({a["stratum"] for a in accepted})},
       "new_per_generator": {g: sum(1 for a in accepted if a["generator"] == g) for g in GENERATORS}}
(R1 / "dedupe_result_topup2.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps(res, indent=1))
