from __future__ import annotations

import itertools
import json
from collections import Counter
from pathlib import Path

JUDGES = ["qwen2.5:14b", "gemma2:9b", "llama3.1:8b"]
FIELDS = ["validity", "class", "gender", "has_budget", "budget_inr", "hinglish"]
NC = "no_consensus"


def jfile(m: str) -> str:
    return f"judge_{m.replace(':', '_').replace('.', '')}.jsonl"


def load_judges(work_dir: Path) -> dict[str, dict[str, dict | None]]:
    out: dict[str, dict[str, dict | None]] = {}
    for m in JUDGES:
        d: dict[str, dict | None] = {}
        for ln in (work_dir / jfile(m)).read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            d[r["cand_id"]] = r["judge"]  # None if all attempts failed
        out[m] = d
    return out


def vote(vals: list) -> object:
    """2-of-3 agreement, else NC. A missing judge answer (None) never counts as a vote."""
    vals = [v for v in vals if v is not None]
    if not vals:
        return NC
    c = Counter(map(repr, vals))
    top, n = c.most_common(1)[0]
    if n >= 2:
        return next(v for v in vals if repr(v) == top)
    return NC


def consensus_for(cid: str, J: dict[str, dict[str, dict | None]]) -> dict:
    per = {m: J[m].get(cid) for m in JUDGES}
    out: dict = {"per_judge": per}
    for f in FIELDS:
        vals = []
        for m in JUDGES:
            j = per[m]
            vals.append(None if j is None or f not in j else j[f])
        if f == "budget_inr":
            hb = vote([None if per[m] is None else per[m]["has_budget"] for m in JUDGES])
            # None is a legitimate value for budget_inr when has_budget is false; keep it as a vote via a sentinel
            vals = [("null" if (per[m] is not None and per[m]["budget_inr"] is None) else vals[i]) for i, m in enumerate(JUDGES)]
            v = vote(vals)
            out[f] = None if (hb is not True) else (NC if v in (NC, "null") else v)
        else:
            out[f] = vote(vals)
    return out


def fleiss_kappa(table: list[list[int]]) -> float:
    """table[i][j] = number of raters assigning item i to category j (n raters constant)."""
    N, k = len(table), len(table[0])
    n = sum(table[0])
    p_j = [sum(row[j] for row in table) / (N * n) for j in range(k)]
    P_i = [(sum(c * c for c in row) - n) / (n * (n - 1)) for row in table]
    Pbar, Pe = sum(P_i) / N, sum(p * p for p in p_j)
    return 1.0 if Pe == 1 else (Pbar - Pe) / (1 - Pe)


def agreement(J: dict[str, dict[str, dict | None]], ids: list[str]) -> dict:
    res: dict = {}
    for f in FIELDS:
        have = [c for c in ids if all(J[m].get(c) is not None for m in JUDGES)]
        cats = sorted({repr(J[m][c][f]) for c in have for m in JUDGES})
        table = [[sum(1 for m in JUDGES if repr(J[m][c][f]) == cat) for cat in cats] for c in have]
        pw = {f"{a}|{b}": round(sum(1 for c in have if J[a][c][f] == J[b][c][f]) / len(have), 4) for a, b in itertools.combinations(JUDGES, 2)}
        all3 = sum(1 for c in have if len({repr(J[m][c][f]) for m in JUDGES}) == 1) / len(have)
        res[f] = {"n_items": len(have), "pairwise_agreement": pw, "all_three_agree": round(all3, 4),
                  "fleiss_kappa": round(fleiss_kappa(table), 4) if len(cats) > 1 else None,
                  "no_consensus": sum(1 for c in have if consensus_for(c, J)[f] == NC)}
    return res
