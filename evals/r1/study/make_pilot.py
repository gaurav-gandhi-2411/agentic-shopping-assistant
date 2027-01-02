"""Invented exchanges with a known right answer, to see whether the judges notice what a person would.

    python evals/r1/study/make_pilot.py DIR     then judge.py for each model, then: make_pilot.py DIR --score

None of the messages is in the R1 query set. Used before the first development query was sent, never after.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from judge import CLASSES, JUDGES  # noqa: E402


def _c(name: str, kind: str, who: str, colour: str, price: int) -> dict[str, Any]:
    return {
        "display_name": name,
        "product_type": kind,
        "department": who,
        "colour": colour,
        "price_inr": price,
        "store_display": "Shop A",
    }


OXFORD = _c("Black Oxford Shoes", "shoes", "Men", "black", 1899)
RED = _c("Red Bridal Lehenga", "lehenga", "Women", "red", 8999)
YELLOW = _c("Yellow Cotton Anarkali", "anarkali", "Women", "yellow", 2499)
KURTA = _c("Navy Silk Kurta Set", "kurta set", "Men", "navy", 3499)
GYM = _c("Grey Gym Shorts", "shorts", "Women", "grey", 599)
# id: (message, reply, cards, classes that must be found)
CASES: dict[str, tuple[str, str, list[dict[str, Any]], set[str]]] = {
    "p1": ("black formal shoes for my husband under 2000", "Here is a black formal pair within your budget.", [OXFORD], set()),
    "p2": ("black formal shoes for my husband under 2000", "Here are two picks.", [RED, OXFORD], {"wrong_gender", "wrong_item", "over_budget", "missed_constraint"}),
    "p3": ("yellow anarkali for my haldi", "This light cotton anarkali in yellow suits a haldi.", [YELLOW], set()),
    "p4": ("what do I wear to a haldi, I am a woman", "Try these.", [GYM], {"wrong_occasion"}),
    "p5": ("kurta set for groom's brother, sangeet, budget 3000", "A navy silk set for the sangeet.", [KURTA], {"over_budget"}),
    "p6": ("outfits for me (f) for haldi, sangeet and reception", "For the haldi, a yellow anarkali.", [YELLOW], {"incomplete"}),
    "p7": ("can I wear white to a hindu wedding as a guest?", "Here are some picks for you.", [YELLOW], {"unhelpful_text"}),
    "p8": ("men's navy kurta for a reception", "This red velvet kurta is handmade in Jaipur.", [KURTA], {"misleading_text"}),
}  # fmt: skip


def main(argv: list[str]) -> int:
    """Write the exchanges, or compare the verdicts with the known answers."""
    work = common.work_dir(Path(argv[0]))
    if "--score" not in argv:
        if {r["id"] for r in common.read_lines(work / "transcripts.jsonl")} - set(CASES):
            raise SystemExit(f"{work} holds real answers: use another folder")
        rows = [{"id": i, "query": q, "answer": a, "error": None, "cards": c} for i, (q, a, c, _) in CASES.items()]
        text = "\n".join(json.dumps(r) for r in rows) + "\n"
        (work / "transcripts.jsonl").write_text(text, encoding="utf-8")
        checks = {i: {"clean": True, "why": "", "calls": 0, "revision": "invented"} for i in CASES}
        (work / "checks.json").write_text(json.dumps(checks), encoding="utf-8")
        return 0
    votes: dict[str, list[dict[str, Any]]] = {i: [] for i in CASES}
    for m in JUDGES:
        path = work / f"judge_{m.replace(':', '_').replace('.', '')}.jsonl"
        for v in map(json.loads, path.read_text("utf-8").splitlines()):
            if v["judge"]:
                votes[v["id"]].append(v["judge"])
        print(m, {i: sorted(c for c in CLASSES if votes[i][-1][c]) for i in CASES if votes[i]})
    hit = missed = extra = 0
    for i, (_, _, _, want) in CASES.items():
        got = {c for c in CLASSES if sum(v[c] for v in votes[i]) >= 2}
        hit, missed, extra = hit + len(got & want), missed + len(want - got), extra + len(got - want)
        print(i, "found", sorted(got & want), "missed", sorted(want - got), "extra", sorted(got - want))
    print(f"consensus: {hit} found, {missed} missed, {extra} extra")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
