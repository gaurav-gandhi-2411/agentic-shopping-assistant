"""Reading a budget from a message. Rules and acceptance: evals/budget/ACCEPTANCE.md (written before the code)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from src.agents.budget_parser import parse_budget
from src.agents.intent_parser import parse_intent

ROOT = Path(__file__).resolve().parents[1]
MIN_DEV_OK = 64  # of 66


def _jsonl(path: str) -> list[dict]:
    return [json.loads(x) for x in (ROOT / path).read_text("utf-8").splitlines() if x.strip()]


ADVERSARIAL = _jsonl("evals/budget/adversarial.jsonl")


def test_the_development_queries_are_read_exactly() -> None:
    said = {
        r["query"]: r["judge_consensus"]["budget_inr"]
        for r in _jsonl("evals/r1/dev_120.jsonl")
        if r["judge_consensus"]["has_budget"] and r["judge_consensus"]["budget_inr"]
    }
    assert len(said) == 66
    wrong = {q: (parse_budget(q), want) for q, want in said.items() if parse_budget(q) != want}
    assert len(said) - len(wrong) >= MIN_DEV_OK, wrong


def test_the_adversarial_set_is_large_enough() -> None:
    assert len({r["query"] for r in ADVERSARIAL}) >= 40


@pytest.mark.parametrize("query", [r["query"] for r in ADVERSARIAL])
def test_a_number_that_is_not_a_budget(query: str) -> None:
    assert parse_budget(query) is None


@pytest.mark.parametrize(
    ("query", "want"),
    [
        # multipliers
        ("saree under 3k", 3000),
        ("saree under 3K", 3000),
        ("saree under 2.5k", 2500),
        ("saree under 5 thousand", 5000),
        ("saree under 5 hazaar", 5000),
        ("saree 5 hazar tak", 5000),
        ("bridal lehenga under 1 lakh", 100_000),
        ("bridal lehenga under 1.5 lac", 150_000),
        ("lehenga budget 2 lakhs", 200_000),
        # currency
        ("kurta ₹1,500", 1500),
        ("kurta Rs 1500", 1500),
        ("kurta Rs.1500", 1500),
        ("kurta rs1500", 1500),
        ("kurta INR 1500", 1500),
        ("kurta 1500 rupees", 1500),
        ("kurta 1500/-", 1500),
        ("lehenga under ₹1,00,000", 100_000),
        # words before
        ("kurta below 2000", 2000),
        ("kurta upto 2000", 2000),
        ("kurta up to 2000", 2000),
        ("kurta max 2000", 2000),
        ("kurta within 2000", 2000),
        ("kurta less than 2000", 2000),
        ("kurta not more than 2000", 2000),
        ("nothing over 5k please", 5000),
        ("my budget for the lehenga is 15000", 15000),
        ("budget: 3000", 3000),
        # around is the stated amount, with nothing added
        ("kurta around 2000", 2000),
        ("kurta about 2k", 2000),
        # words after
        ("kurta 5000 max", 5000),
        ("lehenga 8k budget", 8000),
        ("saree 5000 ke andar", 5000),
        ("saree 8k tak", 8000),
        ("saree 5000 se kam", 5000),
        ("saree 5000 se zyada nahi", 5000),
        ("5000 wali saree", 5000),
        # ranges count with their upper end
        ("saree 5-8k", 8000),
        ("saree 5k-8k", 8000),
        ("saree 5000-8000", 8000),
        ("saree 5000 to 8000", 8000),
        ("saree between 5 and 8 thousand", 8000),
        ("saree between 5000 and 8000", 8000),
        ("saree 5 se 8 hazaar", 8000),
        # beside other numbers
        ("size 42 kurta under 2k", 2000),
        ("wedding on 14 february 2027, budget 8k", 8000),
        ("diwali 2026 budget 5000", 5000),
        ("2 sets, 10k total", 10000),
        ("saree above 2000 but under 5000", 5000),
        ("under 2000 plus size dresses", 2000),
        ("50% off sarees under 3000", 3000),
        # written without spaces
        ("saree under3k", 3000),
        ("saree under₹3000", 3000),
        ("budget-3000", 3000),
        ("saree 3000rs", 3000),
        # a lakh as L, only next to a budget word (3L is also a size)
        ("lehenga under 1.5L", 150_000),
        ("kurta 3L", None),
        # more ways to say it
        ("sarees from 2k to 5k", 5000),
        ("minimum 2k maximum 5k", 5000),
        ("total budget for 2 people 10000", 10000),
        ("i have 5000 to spend", 5000),
        ("saree under five thousand", 5000),
        ("paanch hazaar tak ki saree", 5000),
        ("a 5k saree", 5000),
        # numbers that measure something else
        ("around 1500 guests at the wedding", None),
        ("22k gold zari saree", None),
        ("2 lakh sequins lehenga", None),
        ("my number is 9876543210", None),
        ("wedding on 14-02-2027", None),
        # no amount
        ("budget friendly saree", None),
        ("red saree", None),
        ("", None),
        ("dress under $100", None),
        ("saree under 0", None),
    ],
)
def test_the_forms(query: str, want: int | None) -> None:
    assert parse_budget(query) == want


def test_hostile_input_is_read_quickly() -> None:
    start = time.perf_counter()
    for text in ("5 - " * 500, "under " * 330, "9" * 2000, "not a " * 330 + "5k"):  # 2000 is the API's limit
        parse_budget(text)
    assert time.perf_counter() - start < 2.0


def test_the_intent_carries_the_budget() -> None:
    assert parse_intent("light saree for mehendi under 3k").budget_max_inr == 3000
