"""Failure taxonomy of the judged R1 transcripts (RUBRIC.md). LLM consensus, not human judgement.

    python evals/r1/study/taxonomy.py --work-dir DIR [--freshness freshness.json]

``freshness.json``: {"<store>": {"listed": [handles], "sold_out": [article ids]}} from a catalogue refresh.
Writes ``taxonomy.json`` and ``taxonomy.md`` in DIR.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import common  # noqa: E402
from judge import CLASSES, JUDGES, shown  # noqa: E402
from run_dev import canary, dev_queries  # noqa: E402

from src.refresh.delta import canonical_handle  # noqa: E402

CODE_CLASSES = ("error", "no_products", "card_over_budget")
MIN_KAPPA = 0.40


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval of a share."""
    if n == 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max((mid - half) / d, 0.0), min((mid + half) / d, 1.0)


def fleiss(votes: list[list[bool]]) -> float | None:
    """Agreement beyond chance of three yes/no judges. None when all votes are the same (undefined)."""
    if not votes:
        return None
    n = len(votes[0])
    yes = [sum(v) for v in votes]
    p = sum(yes) / (n * len(votes))
    chance = p * p + (1 - p) * (1 - p)
    if chance == 1:
        return None
    seen = sum((k * k + (n - k) ** 2 - n) / (n * (n - 1)) for k in yes) / len(votes)
    return (seen - chance) / (1 - chance)


def is_stale(card: dict[str, Any], freshness: dict[str, dict[str, Any]]) -> bool | None:
    """Whether the card's product was unlisted or sold out. None: its store was not read."""
    shop = freshness.get(str(card.get("store")))
    if shop is None or not card.get("pdp_handle"):
        return None
    gone = canonical_handle(str(card["pdp_handle"])) not in shop["listed"]
    return gone or str(card.get("article_id")) in shop["sold_out"]


def classify(
    row: dict[str, Any],
    query: dict[str, Any],
    verdicts: list[dict[str, Any]],
    freshness: dict[str, dict[str, Any]],
    revision: str = "unknown",
) -> dict[str, Any]:
    """The classes of one transcript."""
    answer, cards = shown(row)
    said = query["judge_consensus"]
    budget = said.get("budget_inr") if said.get("has_budget") else None
    prices = [c["price_inr"] for c in cards if isinstance(c.get("price_inr"), (int, float))]
    failed = bool(row["error"]) or canary.LLM_BUSY_MESSAGE in row["answer"]
    found = {
        "error": failed,
        "no_products": not failed and not cards,
        "card_over_budget": bool(budget) and any(p > budget for p in prices),
    }
    judged = not failed and len(verdicts) >= 2
    for c in CLASSES:
        found[c] = judged and sum(v[c] for v in verdicts) >= 2
    stale = [is_stale(c, freshness) for c in cards]
    return {
        "id": row["id"],
        "query": row["query"],
        "answer": answer,
        "cards": [
            {k: c.get(k) for k in ("prod_name", "product_type", "price_inr", "store", "over_budget")}
            for c in cards
        ],
        "gender": said["gender"],
        "budget": bool(said["has_budget"]),
        "category": query["stratum"],
        "revision": revision,
        "judged": judged or failed,
        "classes": [c for c in (*CODE_CLASSES, *CLASSES) if found[c]],
        "stale_cards": sum(s is True for s in stale),
        "stale_unknown": sum(s is None for s in stale),
        "reasons": [f"{v['cards_check']} / {v['text_check']}" for v in verdicts],
    }


def tabulate(
    items: list[dict[str, Any]], kappas: dict[str, tuple[float | None, float | None]]
) -> list[dict[str, Any]]:
    """One line per class, most frequent first; classes the judges do not agree on come last."""
    n = len(items)
    out = []
    for c in (*CODE_CLASSES, *CLASSES):
        hit = [x for x in items if c in x["classes"]]
        kappa, unanimous = kappas.get(c, (None, None))
        by: Callable[[str], dict[str, str]] = lambda key, hit=hit: {  # noqa: E731
            str(g): f"{sum(x[key] == g for x in hit)}/{sum(x[key] == g for x in items)}"
            for g in sorted({x[key] for x in items}, key=str)
        }
        out.append(
            {
                "class": c,
                "count": len(hit),
                "share": len(hit) / n if n else 0.0,
                "interval": wilson(len(hit), n),
                "with_stale_row": sum(x["stale_cards"] > 0 for x in hit),
                "kappa": kappa,
                "all_three_agree": unanimous,
                "usable": c in CODE_CLASSES or (kappa is not None and kappa >= MIN_KAPPA),
                "gender": by("gender"),
                "budget": by("budget"),
                "revision": by("revision"),
                "examples": [x["id"] for x in hit[:5]],
            }
        )
    return sorted(out, key=lambda r: (not r["usable"], -r["count"]))


def main(argv: list[str] | None = None) -> int:
    """CLI entry."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work-dir", required=True, type=Path)
    ap.add_argument("--freshness", type=Path, default=None)
    a = ap.parse_args(argv)

    work = common.work_dir(a.work_dir)
    rows, left_out = common.usable(work)
    checks = common.read_checks(work)
    votes: dict[str, dict[str, dict[str, Any]]] = {}
    for m in JUDGES:
        for v in common.read_lines(work / f"judge_{m.replace(':', '_').replace('.', '')}.jsonl"):
            if v["judge"]:
                votes.setdefault(v["id"], {})[m] = v["judge"]
    fresh = json.loads(a.freshness.read_text("utf-8")) if a.freshness else {}
    fresh = {s: {k: set(v) for k, v in d.items()} for s, d in fresh.items()}
    queries = {q["id"]: q for q in dev_queries()}
    items = [
        classify(r, queries[r["id"]], list(votes.get(r["id"], {}).values()), fresh, checks[r["id"]]["revision"])
        for r in rows
    ]
    full = [v for r in rows if len(v := votes.get(r["id"], {})) == len(JUDGES)]
    kappas = {}
    for c in CLASSES:
        table = [[v[m][c] for m in JUDGES] for v in full]
        same = sum(len(set(t)) == 1 for t in table) / len(table) if table else None
        kappas[c] = fleiss(table), same
    judged = [x for x in items if x["judged"]]
    result = {
        "label": "LLM consensus of three local models, not human judgement",
        "transcripts": len(items),
        "left_out": left_out,  # another model answered, or a 429 came in between
        "unjudged": len(items) - len(judged),
        "no_failure_found": sum(not x["classes"] for x in judged),
        "with_stale_row": sum(x["stale_cards"] > 0 for x in judged),
        "cards": sum(len(x["cards"]) for x in items),
        "stale_cards": sum(x["stale_cards"] for x in items),
        "stale_unknown": sum(x["stale_unknown"] for x in items),
        "classes": tabulate(judged, kappas),
        "items": items,
    }
    (work / "taxonomy.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), "utf-8")
    md = [f"n={len(judged)} judged transcripts, {len(left_out)} left out. {result['label']}.", ""]
    md += ["| class | count | share (95%) | with a stale row | kappa | all three agree | usable |"]
    md += ["|---|---|---|---|---|---|---|"]
    for r in result["classes"]:
        lo, hi = r["interval"]
        kappa = "n/a" if r["kappa"] is None else f"{r['kappa']:.2f}"
        same = "n/a" if r["all_three_agree"] is None else f"{r['all_three_agree']:.0%}"
        md.append(
            f"| {r['class']} | {r['count']} | {r['share']:.0%} ({lo:.0%} to {hi:.0%}) "
            f"| {r['with_stale_row']} | {kappa} | {same} | {'yes' if r['usable'] else 'no'} |"
        )
    (work / "taxonomy.md").write_text("\n".join(md) + "\n", "utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
