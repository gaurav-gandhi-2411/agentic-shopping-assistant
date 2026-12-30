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
from src.agents.wearer import _PLAIN_WORDS, KIDS_ANSWER
from src.catalogue.suits import is_suit_row
from src.memory.conversation import ConversationMemory
from src.retrieval.hybrid_search import HybridRetriever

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
        "sherwani for my husband, also kids wear",
        "i need a saree. also something for kids",
        "kids wear and a saree for mummy",
        "a saree and something for kids",
        "outfits for my kids and my wife",
        "kurta for my kids and my husband",
        "saree for my wife, kurta for my 5 year old son",
        "kids party dress for mom",
        "outfit for babies first birthday, i am the mother",
        # no child at all
        "outfit for children's day for teachers",
        "i want to replace my 3 year old lehenga",
        "my 2 year old kurtas are faded, show new ones",
        "my lehenga is 3 year old, show me new ones",
        # kids' wear is refused, complained about, or only part of the request
        "no kids wear please, show sarees",
        "lehenga under 5000, kids section not needed",
        "i don't want kids clothes",
        "kids wear nahi chahiye, saree dikhao",
        "why do you show kids wear, i want saree",
        "stop showing kids clothes",
        "this looks like kids wear, show something mature",
        "i look like a kid in kurtas, help",
        "ethnic wear for kids and elders",
        "kids wear for grown ups too",
        "kids kurta, mine too",
        "these are kids clothes, i want a saree",
        "show sarees. kids wear was wrong",
        "ye kids wear kyu dikha rahe ho",
        "kids wale kapde dikha rahe ho, mujhe saree chahiye",
        "ye toh kids wear hai",
        "these clothes are for kids, i want sarees",
        "my 5 year old son clothes are fine, i need a saree",
        "my 8 year old son dress code for school function, suggest saree",
        "my 4 year old daughter kapde pe daag lagati hai, dark saree dikhao",
        "my 3 year old daughter dress got torn, i need a new saree",
        "5 year old son wear is sorted, show me lehengas",
        "my 7 year old daughter lehenga is ready, mine is not, show sarees",
        "kids wear done, lehenga now",
        "saree and kids kurta",
        # only plain words, but a second garment, or the asker's own
        "kids clothes, i want a lehenga",
        "only kids clothes? show lehengas",
        "got kids clothes, show me lehengas",
        "kids wear hai, mujhe lehenga dikhao",
        "my 5 year old daughter dress hai, mujhe lehenga chahiye",
        "kids ke dress do, mujhe lehenga",
        "lehenga in the colour of my kids dress",
        "show me kids wear with lehenga",
        "lehenga with kids wear set",
        "i have 2 kids need dresses",
        "i have small kids suggest kurtas",
        "i wear kids size",
        "i can wear kids size show dresses",
        "outfit for me and kids",
        "kids wear for me",
        "wear for diwali and kids",
    ],
)
def test_a_request_for_adults_and_kids_is_not_a_kids_request(query: str) -> None:
    """The adult half can be answered, so it must be."""
    assert parse_intent(query).for_kids is False


@pytest.mark.parametrize(
    "query",
    [
        "outfit for my 5 year old son",
        "lehenga for my 7 year old daughter",
        "flower girl dress, not too big",
        "kids kurta and pyjama for diwali",
        "bachon ke liye kurta",
        "5 saal ke bete ke liye kurta",
        "3 year old ke liye lehenga",
        "5 year old boy kurta",
        "show me kids wear under 1500",
        "i want a red lehenga for my 6 year old daughter for diwali",
        "do you have kids clothes",
        "mujhe bachon ke liye kurta chahiye",
        "party wear dress for toddlers please",
        "do you sell kids clothes",
        "what do you have for kids",
        "bachon ke kapde hai kya",
        "trendy kids wear",
        "cheap kids clothes",
        "kids night suit",
        "kids ethnic wear for raksha bandhan",
        "complete look for my kid",
        "kids size kurta",
        "kids lehenga also in pink",
        "kids kurta plus size",
    ],
)
def test_a_request_for_a_child_alone(query: str) -> None:
    assert parse_intent(query).for_kids is True


@pytest.mark.parametrize(
    ("query", "gender"),
    [
        # as before this change: the event is named without "'s", so the relative is still the wearer
        ("outfit for dad engagement", "men"),
        ("something for dad reception", "men"),
        ("kurta for husband anniversary", "men"),
        ("outfit for my wife anniversary", "women"),
        ("dress for my girlfriend engagement", "women"),
        ("i need an outfit for dad engagement", "men"),
        # ... unless the person asking is the one who dresses for it
        ("suggest something to wear to my brother wedding", None),
        ("what should i wear for my sister engagement", None),
        ("my brother wedding is next week, i need an outfit", None),
        ("my sister wedding is coming, what should i wear", None),
        ("outfit for brother reception, i am his sister", "women"),
        # the groom's own event is what he dresses for
        ("groom's haldi outfit", "men"),
        ("bride's sangeet look", "women"),
        # "for" decides between two people
        ("my dad is coming too, outfit for my sister", "women"),
        ("my wife asked for this, kurta for papa", "men"),
        # an opinion or company is not a wearer
        ("my husband says i need something festive", None),
        ("going with my husband, need a festive outfit", None),
        ("me and my husband are attending a wedding", None),
    ],
)
def test_who_is_the_wearer(query: str, gender: str | None) -> None:
    assert parse_intent(query).gender == gender


def test_half_of_a_couple_does_not_decide_the_gender() -> None:
    assert parse_intent("my friend and her husband need outfits").gender != "men"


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
        "which colour suits dark skin",
        "which colour suits wheatish people",
        "what colours suit dusky girls",
        "kaunsa colour suit karega",
        "ye colour mujhe suit karega kya",
        "black suit karta hai kya",
        "kaunsa colour suit kregi",
        "ye colour suit nahi karta",
        "kaunsa colour suit kar sakta hai",
        "white suits dark skin",
        "does black suit fair skin",
        "will red suit my complexion",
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
        ("Dogs' Maroon Silk Blend Tuxedo Suit", "Tuxedo", "men", set()),
    ],
)
def test_which_rows_are_suits(title: str, product_type: str, gender: str, kinds: set[str]) -> None:
    got = {k for k in ("suit", "ethnic_suit", "western_suit") if is_suit_row(k, title, product_type, gender)}
    assert got == kinds


def test_a_business_suit_for_women_is_any_suit() -> None:
    """No store has a women's tailored suit, so asking for only those finds nothing."""
    assert parse_intent("business suit for women").garment_type == "suit"


@pytest.mark.parametrize(
    "query",
    [
        "do you have black suits",
        "can i get a suit for a wedding",
        "show me the suits you have",
        "what colour suit should i buy",
        "which colour suit goes with brown shoes",
        "what colour suits do you have",
        "peach color suit",
        "laal colour ka suit",
        "show dark colour suits",
        "colour wala suit dikhao",
        "would like a grey suit",
        "would love to see suits",
        "i will need a suit",
        "do men suits come in grey",
        "can u show suits",
        "do show me suits",
        "suits flattering my figure",
    ],
)
def test_a_question_about_suits_is_a_suit_request(query: str) -> None:
    assert parse_intent(query).garment_type == "suit"


def test_a_suit_search_returns_only_suits() -> None:
    rows = [
        ("s1", "Black Suit | TULA", "Fashion", "men"),
        ("s2", "Red Embroidered Straight Suit With Dupatta", "suits", "women"),
        ("n1", "Pink Printed Night Suit", "Night Suit", "women"),
        ("k1", "Black Printed Kurta", "kurta", "men"),
    ]
    frame = pd.DataFrame([
        {
            "article_id": a, "store": "libas", "product_type_name": pt, "gender": g, "prod_name": t, "display_name": t,
            "detail_desc": "", "image_url": None, "price_inr": 900.0, "pdp_handle": None, "pdp_live": True,
            "facets": {"product_type_name": pt},
        }
        for a, t, pt, g in rows
    ])
    dense, sparse = MagicMock(), MagicMock()
    dense.article_ids = [r[0] for r in rows]
    dense.search.return_value = sparse.search.return_value = [(r[0], 1.0) for r in rows]
    retriever = HybridRetriever(
        dense, sparse, frame, {"retrieval": {"final_k": 10, "top_k": 10, "rrf_k": 60, "store_diversity": 0.0}}
    )
    for kind, expected in (("suit", {"s1", "s2"}), ("ethnic_suit", {"s2"}), ("western_suit", {"s1"})):
        found = retriever.search("suit", filters={"product_type_name": kind})
        assert {i["article_id"] for i in found} == expected
        assert set(sparse.search.call_args.kwargs["allowed_ids"]) == expected


def test_words_that_can_mean_an_adult_are_not_plain() -> None:
    risky = {"is", "are", "these", "this", "like", "not", "no", "why", "saree", "sarees", "also", "too", "bhi", "mine", "myself"}
    assert not risky & _PLAIN_WORDS


@pytest.mark.parametrize("query", ["mujhe suit chahiye", "suit kar do show", "punjabi suit dikhao"])
def test_hinglish_suit_requests(query: str) -> None:
    assert parse_intent(query).garment_type in {"suit", "ethnic_suit"}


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
