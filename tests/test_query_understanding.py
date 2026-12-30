"""Who the clothes are for, and which garment is meant.

The cases are in evals/fixtures/query_understanding.jsonl. "dev" rows are development queries that failed on the
first day of the R1 study; "new" rows were written for this test, before the code. A field that is absent from a
row is not checked, because the query does not settle it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.agents.graph import build_graph
from src.agents.intent_parser import merge_with_context, parse_intent
from src.agents.wearer import KIDS_ANSWER
from src.catalogue.suits import is_suit_row
from src.memory.conversation import ConversationMemory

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


@pytest.mark.parametrize(
    ("query", "gender"),
    [
        ("traditional punjabi dress for mehendi", "women"),
        ("traditional dress for men", "men"),
        ("ethnic dress for my brother", "men"),
    ],
)
def test_an_ethnic_dress_is_for_women_unless_the_message_says_otherwise(query: str, gender: str) -> None:
    """As before, when "dress" meant the western garment and only women's items came back."""
    assert parse_intent(query).gender == gender


def test_a_garment_in_another_part_of_the_message_does_not_make_a_suit_ethnic() -> None:
    query = "mehendi ke liye light kurtas, wedding ke liye suit, all under 5k"
    assert parse_intent(query).garment_type == "suit"


@pytest.mark.parametrize(
    ("title", "product_type", "gender", "kinds"),
    [
        ("Red Embroidered Velvet Straight Suit With Dupatta", "suits", "women", {"suit", "ethnic_suit"}),
        ("Yellow Cotton Suit Set For Women", "Suit Sets", "women", {"suit", "ethnic_suit"}),
        ("MLS PATHANI SUIT", "PATHANI SUIT", "men", {"suit", "ethnic_suit"}),
        ("Black Suit | TULA", "Fashion", "men", {"suit", "western_suit"}),
        ("MLS Designer 5Pcs", "Tuxedo", "men", {"suit", "western_suit"}),
        ("Pink Printed Night Suit", "Night Suit", "women", set()),
        ("Cotton Nightsuit Set", "nightwear", "women", set()),
        ("Black Tracksuit", "Fashion", "men", set()),
        ("Men's Black Solid Imported Suiting Blazer", "blazer", "men", set()),
        ("Green Cotton Dupatta", "dupatta", "women", set()),
    ],
)
def test_which_rows_are_suits(title: str, product_type: str, gender: str, kinds: set[str]) -> None:
    got = {k for k in ("suit", "ethnic_suit", "western_suit") if is_suit_row(k, title, product_type, gender)}
    assert got == kinds


CONFIG: dict[str, Any] = {
    "agent": {"max_iterations": 3},
    "memory": {"recent_turns": 6, "summary_trigger_turns": 12},
    "retrieval": {"final_k": 5},
}


def _ask(query: str) -> tuple[dict[str, Any], MagicMock]:
    """One message through the real graph, with a fake retriever and a model that routes everything to search."""
    row = {
        "prod_name": "Plain Kurta", "display_name": "Plain Kurta", "detail_desc": "", "facets": {},
        "gender": "men", "colour_group_name": "Black", "product_type_name": "kurta", "price_inr": 999.0,
        "department_name": "N/A", "index_group_name": "N/A", "garment_group_name": "N/A", "store": "jadeblue",
    }
    retriever = MagicMock()
    retriever.search.return_value = []
    llm = MagicMock()
    llm.generate.return_value = json.dumps({"action": "search", "query": query, "filters": {}})
    llm.chat.return_value = "Nothing."
    frame = pd.DataFrame([{**row, "article_id": t, "product_type_name": t} for t in ("kurta", "dress", "dupatta")])
    agent = build_graph(retriever, frame, llm, CONFIG, streaming_mode=False)
    out = agent.invoke({
        "messages": [{"role": "user", "content": query}], "user_query": query, "current_plan": None,
        "retrieved_items": [], "filters": {}, "tool_calls": [], "final_answer": None, "iteration": 0,
        "new_items_this_turn": False, "out_of_catalogue": False, "_memory": ConversationMemory(llm, CONFIG),
    })
    return out, retriever


def test_a_kids_request_gets_the_plain_answer_and_no_search() -> None:
    out, retriever = _ask("need kids wear for diwali")
    assert out["final_answer"] == KIDS_ANSWER
    retriever.search.assert_not_called()


def _first_filters(retriever: MagicMock) -> dict[str, Any]:
    return retriever.search.call_args_list[0].kwargs["filters"] or {}


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("mama ji ki side profiles ke liye kuch design ideas hai, stylish aur sober chahiye", {"gender": "men"}),
        ("reception suit", {"product_type_name": "suit"}),
        ("three piece suit for men", {"product_type_name": "western_suit", "gender": "men"}),
        ("find me nice dupattas", {"product_type_name": "dupatta", "gender": "women"}),
    ],
)
def test_the_search_is_limited_to_what_was_understood(query: str, expected: dict[str, str]) -> None:
    _, retriever = _ask(query)
    assert expected.items() <= _first_filters(retriever).items()


def test_an_ethnic_dress_is_not_searched_as_a_western_dress() -> None:
    _, retriever = _ask("find a traditional punjabi dress")
    assert "product_type_name" not in _first_filters(retriever)
    assert "dress" not in retriever.search.call_args_list[0].args[0]
