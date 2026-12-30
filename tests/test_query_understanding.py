"""Who the clothes are for, and which garment is meant.

The cases are in evals/fixtures/query_understanding.jsonl. "dev" rows are development queries that failed on the
first day of the R1 study; "new" rows were written for this test, before the code. A field that is absent from a
row is not checked, because the query does not settle it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.agents.intent_parser import merge_with_context, parse_intent

ROOT = Path(__file__).resolve().parents[1]
CASES: list[dict[str, Any]] = [
    json.loads(line)
    for line in (ROOT / "evals/fixtures/query_understanding.jsonl").read_text("utf-8").splitlines()
]


def test_the_set_is_what_it_claims_to_be() -> None:
    dev = {
        r["id"]: r["query"]
        for r in map(
            json.loads, (ROOT / "evals/r1/dev_120.jsonl").read_text("utf-8").splitlines()
        )
    }
    assert sum(c["source"] == "new" for c in CASES) >= 30
    for case in CASES:
        if case["source"] == "dev":
            assert dev[case["id"]] == case["query"]
    assert len({c["query"] for c in CASES}) == len(CASES)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_case(case: dict[str, Any]) -> None:
    intent = parse_intent(case["query"])
    got = {"gender": intent.gender, "kids": intent.for_kids, "garment": intent.garment_type}
    assert {k: got[k] for k in got if k in case} == {k: case[k] for k in got if k in case}


@pytest.mark.parametrize(
    "query",
    [
        "diwali party ke liye kuch stylish outfit chahiye, kuch kids ke liye bhi",
        "diwali outfit for me and my kids",
        "kurta for my husband and kids",
    ],
)
def test_a_request_for_adults_and_kids_is_not_a_kids_request(query: str) -> None:
    """The adult half can be answered, so it must be."""
    assert parse_intent(query).for_kids is False


def test_kids_do_not_carry_over_to_the_next_message() -> None:
    later = merge_with_context(parse_intent("sarees for me"), {"garment_type": None})
    assert later.for_kids is False


@pytest.mark.parametrize(
    ("query", "gender"),
    [
        ("jija ji ke liye saree for wedding, under 4k", "women"),
        ("sherwani for my sister's wedding", "men"),
        ("bhaiya lehenga dikhao", "women"),
    ],
)
def test_a_garment_only_one_gender_wears_beats_a_relative(query: str, gender: str) -> None:
    """Filtering sarees to men finds nothing at all."""
    assert parse_intent(query).gender == gender


@pytest.mark.parametrize(
    "query",
    [
        "mama earth style prints",
        "nana patekar style",
        "mama mia theme party outfit",
        "son of sardaar theme outfit",
        "suitable for office",
        "swimsuit",
        "jumpsuit for a party",
        "tracksuit",
        "does this suit my body type",
    ],
)
def test_words_that_only_look_like_a_relative_or_a_suit(query: str) -> None:
    intent = parse_intent(query)
    assert intent.gender is None
    assert intent.garment_type not in ("suit", "ethnic_suit", "western_suit")
