from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TARGETS, parse_cli  # noqa: E402
from consensus import consensus_for, load_judges  # noqa: E402

# Step 4 of the pre-registered plan: re-sample from the screened pool, seed 42, measure of record = judge consensus.
SEED = 42
GOAL = {"women": 0.45, "men": 0.40, "km": 0.15}
SPEC = ("women", "men", "kids", "mixed")


def grp(g: str) -> str:
    return "km" if g in ("kids", "mixed") else g


R1, _ = parse_cli("R1 re-sample from the screened pool (seed 42)")
IN = R1 / "in"
J = load_judges(R1)
orig = [json.loads(x) for x in (IN / "queries.jsonl").read_text(encoding="utf-8").splitlines()]
pool = {p["cand_id"]: p for p in (json.loads(x) for x in (IN / "pool_after_topup.jsonl").read_text(encoding="utf-8").splitlines())}
for ln in (R1 / "pool_topup2_new.jsonl").read_text(encoding="utf-8").splitlines():
    p = json.loads(ln)
    pool[p["cand_id"]] = p
screened = {json.loads(x)["cand_id"] for x in (R1 / "screen_input700.jsonl").read_text(encoding="utf-8").splitlines()}
pool = {c: p for c, p in pool.items() if c in screened}  # only screened candidates are eligible (orig 300 + 250 new + 150 reserve)
cons = {cid: consensus_for(cid, J) for cid in pool}
for cid in pool:
    pool[cid]["cons"] = cons[cid]


def is_bad(cid: str) -> bool:
    return cons[cid]["validity"] == "incoherent"


def cgender(cid: str) -> str:
    return cons[cid]["gender"]


selected: dict[str, dict] = {}  # slot id -> candidate
for q in orig:
    selected[q["id"]] = pool[q["cand_id"]]
rng = random.Random(SEED)
# seed-42 order of replacement candidates per stratum (sorted by cand_id first so the order is reproducible)
order: dict[str, list[str]] = {}
for s in TARGETS:
    ids = sorted(c for c, p in pool.items() if p["stratum"] == s)
    rng.shuffle(ids)
    order[s] = ids
used = {p["cand_id"] for p in selected.values()}
rep_log: list[dict] = []
swap_log: list[dict] = []

# --- (a) replace consensus-incoherent items, same stratum, seed-42 order
for slot in sorted(selected):
    cur = selected[slot]
    if is_bad(cur["cand_id"]):
        for cid in order[cur["stratum"]]:
            if cid not in used and not is_bad(cid):
                used.add(cid)
                selected[slot] = pool[cid]
                rep_log.append({"slot": slot, "out": cur["cand_id"], "out_query": cur["query"], "in": cid, "in_query": pool[cid]["query"],
                                "stratum": cur["stratum"], "reason": "consensus incoherent"})
                break
        else:
            raise SystemExit(f"no replacement for {slot}")


def shares() -> tuple[dict[str, int], int]:
    cnt = {"women": 0, "men": 0, "km": 0}
    for p in selected.values():
        g = cgender(p["cand_id"])
        if g in SPEC:
            cnt[grp(g)] += 1
    return cnt, sum(cnt.values())


# --- (b) minimal gender swaps: out = over-represented class (seed-42 order), in = same stratum, under-represented class
# stop once women within 45 +/- 1pp, men 40 +/- 1.5pp, km 15 +/- 1.5pp (tighter than the registered 2/3/3 so the verdict has margin)
swap_rng = random.Random(SEED + 1)
stop_at = {"women": 0.01, "men": 0.015, "km": 0.015}
n_swaps = 0
before_cnt, before_n = shares()
while True:
    cnt, n = shares()
    dev = {k: cnt[k] / n - GOAL[k] for k in GOAL}
    if all(abs(dev[k]) <= stop_at[k] for k in GOAL):
        break
    under = min(dev, key=lambda k: dev[k])
    over = max(dev, key=lambda k: dev[k])
    if dev[under] >= 0 or dev[over] <= 0:
        break
    outs = [slot for slot, p in selected.items() if cons[p["cand_id"]]["gender"] in SPEC and grp(cgender(p["cand_id"])) == over]
    swap_rng.shuffle(outs)
    done = False
    for slot in outs:
        cur = selected[slot]
        for cid in order[cur["stratum"]]:
            if cid in used or is_bad(cid) or cgender(cid) not in SPEC or grp(cgender(cid)) != under:
                continue
            used.add(cid)
            selected[slot] = pool[cid]
            swap_log.append({"slot": slot, "out": cur["cand_id"], "out_query": cur["query"], "out_consensus_gender": cgender(cur["cand_id"]),
                             "in": cid, "in_query": pool[cid]["query"], "in_consensus_gender": cgender(cid), "stratum": cur["stratum"],
                             "reason": f"gender quota: {over} over-represented, {under} under-represented"})
            done = True
            break
        if done:
            break
    if not done:
        print("STUCK: no candidate to swap", over, under)
        break
    n_swaps += 1

# --- outputs
final = []
orig_by_slot = {q["id"]: q for q in orig}
for slot in sorted(selected):
    p = selected[slot]
    c = p["cons"]
    final.append({"id": slot, "cand_id": p["cand_id"], "query": p["query"], "stratum": p["stratum"], "generator": p["generator"],
                  "origin": ("original_300" if p["cand_id"] == orig_by_slot[slot]["cand_id"] else "swapped_in"),
                  "judge_consensus": {f: c[f] for f in ("validity", "class", "gender", "has_budget", "budget_inr", "hinglish")},
                  "heuristic": {"gender": p["gender"], "hinglish": p["hinglish"], "has_budget": p["has_budget"], "budget_inr": p["budget_inr"]},
                  "generator_label": {"gender": p.get("gen_gender"), "hinglish": p.get("gen_hinglish"), "has_budget": p.get("gen_has_budget")},
                  "topup2": bool(p.get("topup2")), "per_judge": c["per_judge"]})
(R1 / "final_300.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in final) + "\n", encoding="utf-8", newline="\r\n")
(R1 / "replacements_log.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rep_log) + ("\n" if rep_log else ""), encoding="utf-8")
(R1 / "swaps_log.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in swap_log) + ("\n" if swap_log else ""), encoding="utf-8", newline="\r\n")
cnt, n = shares()
print(json.dumps({"n_final": len(final), "replacements": len(rep_log), "swaps": len(swap_log), "gender_before_swaps": before_cnt,
                  "n_spec_before": before_n, "gender_after": cnt, "n_spec_after": n,
                  "share_after": {k: round(v / n, 4) for k, v in cnt.items()}}, indent=1))
