"""The budget over a whole conversation, and the nearest options (evals/budget/ACCEPTANCE.md, conditions 3 and 4).

Found by the independent check of the first version. Hermetic: synthetic catalogue, scripted model, no network.
"""

from __future__ import annotations

import unittest.mock as mock
from typing import Any

import pandas as pd
import pytest

from api.budget_guard import apply_budget_guard, catalogue_prices
from api.routes.chat import _build_invoke_state, _fresh_session, _persist_result
from src.agents.budget_parser import _ABOUT_TERMS, parse_budget, replacement
from src.agents.graph import _gibberish_check_applies, _session_budget, build_graph
from src.agents.nearest import nearest_above, over_budget_reply
from src.retrieval.hybrid_search import HybridRetriever
from tests.test_plain_search_postprocess_graph import _CONFIG, _LLM, _row

STORES = ("libas", "fashor", "tjori", "vastramay", "kisah")


def _typed(i: int, kind: str, gender: str, title: str, price: float, text: str, colour: str = "Yellow") -> dict[str, Any]:
    row = _row(i, STORES[i % 5], gender, title, price, colour)
    row["detail_desc"] = text
    row["product_type_name"] = row["facets"]["product_type_name"] = kind
    return row


def _shop() -> list[dict[str, Any]]:
    """Expensive products first in every search, cheap ones after them."""
    rows, i = [], 0
    for price in (9000.0, 6000.0, 4000.0, 1400.0, 1100.0, 900.0):
        for gender in ("women", "men"):
            for kind, title in (("kurta", "Silk Kurta Set"), ("lehenga" if gender == "women" else "sherwani", "Festive Set")):
                rows.append(_typed(i, kind, gender, f"{title} {i}", price, "festive embroidered haldi wedding"))
                i += 1
            for kind, title in (("footwear", "Embroidered Juttis"), ("jewellery", "Gold Necklace Set")):
                rows.append(_typed(i, kind, gender, f"{title} {i}", price, "festive ethnic", "Gold"))
                i += 1
    return rows


_NAMES = ("Marigold", "Peacock", "Lotus", "Jasmine", "Mogra", "Banyan", "Tulsi", "Neem", "Saffron", "Henna", "Indigo", "Sandal")


class Talk:
    """A conversation as the server holds it: the session is saved after each message, the cards pass the guard."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.frame = pd.DataFrame(rows)
        ids = self.frame["article_id"].tolist()
        self.queries: list[str] = []

        def find(query: str, top_k: int = 50, allowed_ids: Any = None) -> list[tuple[str, float]]:
            """Catalogue order, narrowed before the cut like the real keyword search."""
            self.queries.append(query)
            kept = ids if allowed_ids is None else [a for a in ids if a in set(allowed_ids)]
            return [(a, 1.0 / (n + 1)) for n, a in enumerate(kept[:top_k])]

        dense, sparse = mock.MagicMock(), mock.MagicMock()
        dense.search.return_value = []  # the keyword search alone decides what is found
        sparse.search.side_effect = find
        dense.article_ids = ids
        self.llm = _LLM()
        retriever = HybridRetriever(dense, sparse, self.frame, _CONFIG)
        self.agent = build_graph(retriever, self.frame, self.llm, _CONFIG, streaming_mode=False)
        self.session = _fresh_session(self.llm, _CONFIG)

    def say(self, message: str) -> dict[str, Any]:
        result = self.agent.invoke(_build_invoke_state(self.session, message))
        result = apply_budget_guard(result, message, catalogue_prices(self.frame))
        _persist_result(self.session, result)
        return result


def _cards(result: dict[str, Any]) -> list[dict[str, Any]]:
    if not result["new_items_this_turn"]:
        return []
    looks = result.get("outfit_variants") or []
    out = [*result["retrieved_items"], *(result.get("more_options") or []), *(result.get("partner_retrieved_items") or [])]
    return out + [c for v in looks for c in [v.get("seed_item"), *v["complements"]] if c]


def _unlabelled_over(result: dict[str, Any], cap: float) -> list[float]:
    return [c["price_inr"] for c in _cards(result) if c["price_inr"] > cap and not c.get("_over_budget")]


# --- the budget stays in force ---------------------------------------------------------------------------


def test_the_partner_look_keeps_the_budget_of_the_first_look() -> None:
    talk = Talk(_shop())
    assert _cards(talk.say("haldi outfit for women under 1500"))
    result = talk.say("what should my husband wear with this")
    assert _cards(result) and _unlabelled_over(result, 1500) == []


def test_a_later_look_budget_replaces_an_earlier_search_budget() -> None:
    talk = Talk(_shop())
    talk.say("kurta for women under 10000")
    talk.say("haldi outfit for women under 1500")
    for message in ("what should my husband wear with this", "swap the jewellery", "swap the jewellery in this look"):
        result = talk.say(message)
        assert _unlabelled_over(result, 1500) == [], message
    assert talk.session["filters"]["price_max"] == 1500


def test_a_comparison_labels_what_is_over_the_earlier_budget() -> None:
    talk = Talk(_shop())
    talk.say("kurta for women under 2000")
    over = [r for r in _shop() if r["price_inr"] > 2000][:2]
    talk.session["retrieved_items"] = [{**r, "price_inr": r["price_inr"]} for r in over]
    result = talk.say("compare the first two")
    assert len(_cards(result)) == 2 and _unlabelled_over(result, 2000) == []


@pytest.mark.parametrize("message", ["under 1200", "my budget is 1200", "1200 budget", "budget 1.2k"])
def test_a_budget_alone_repeats_the_last_search_within_it(message: str) -> None:
    talk = Talk(_shop())
    talk.say("kurta for women")
    cards = _cards(talk.say(message))
    assert cards and all(c["price_inr"] <= 1200 for c in cards)
    assert {(c["product_type"], c["gender"]) for c in cards} == {("kurta", "women")}


def test_a_budget_alone_after_a_look_makes_the_look_within_it() -> None:
    talk = Talk(_shop())
    talk.say("haldi outfit for women")
    result = talk.say("under 1500")
    assert result.get("outfit_variants") and _cards(result) and _unlabelled_over(result, 1500) == []


def test_a_budget_alone_that_nothing_fits_shows_the_nearest() -> None:
    talk = Talk(_shop())
    talk.say("kurta for women")
    result = talk.say("under 500")
    assert [c["price_inr"] for c in _cards(result)][:2] == [900.0, 1100.0]
    assert all(c["_over_budget"] for c in _cards(result)) and "₹500" in result["final_answer"]


def test_a_smaller_budget_in_the_message_wins_over_the_saved_one() -> None:
    talk = Talk(_shop())
    talk.say("kurta for women under 5000")
    result = talk.say("kurta for women under 1000")
    assert _cards(result) and all(c["price_inr"] <= 1000 for c in _cards(result))


# --- the nearest options -----------------------------------------------------------------------------------


def test_the_nearest_options_are_the_cheapest_even_deep_in_the_list() -> None:
    dear = [_row(i, STORES[i % 5], "women", f"Kurta design {i}", 3000.0 + i) for i in range(200)]
    cheap = [_row(300 + i, STORES[i], "women", f"Plain kurta {i}", 700.0 + i) for i in range(3)]
    result = Talk([*dear, *cheap]).say("kurta for women under 500")
    assert [c["price_inr"] for c in _cards(result)][:3] == [700.0, 701.0, 702.0]


def test_the_nearest_anchors_of_a_look_are_the_cheapest_too() -> None:
    dear = [_typed(i, "lehenga", "women", f"Embroidered Lehenga Choli {i}", 9000.0 + i, "festive lehenga choli", "Pink") for i in range(120)]
    cheap = _typed(400, "lehenga", "women", "Printed Lehenga Choli", 2000.0, "festive lehenga choli", "Pink")
    result = Talk([*dear, cheap]).say("sangeet outfit for women under 1k")
    assert _cards(result)[0]["price_inr"] == 2000.0 and _cards(result)[0]["_over_budget"]


def test_the_reply_only_speaks_of_the_options_it_shows() -> None:
    result = Talk(_shop()).say("kurta for women under 500")
    shown = min(c["price_inr"] for c in _cards(result))
    assert f"₹{shown:,.0f}" in result["final_answer"]
    assert "prices start" not in result["final_answer"] and "Nothing in our partner stores" not in result["final_answer"]


def test_kids_products_and_unwanted_colours_are_no_nearest_option() -> None:
    kids = _row(1, "libas", "women", "Kids Girls Kurta Set", 700.0)
    result = Talk([kids, _row(2, "fashor", "women", "Silk Kurta", 900.0)]).say("kurta for women under 500")
    assert [c["price_inr"] for c in _cards(result)] == [900.0]
    talk = Talk([_row(1, "libas", "women", "Kurta one", 700.0, "Red"), _row(2, "fashor", "women", "Kurta two", 900.0, "Blue")])
    result = talk.say("kurta for women not red under 500")
    assert [c["price_inr"] for c in _cards(result)] == [900.0]


def test_dress_material_is_no_nearest_option() -> None:
    material = _typed(1, "dress", "women", "Unstitched Dress Material Cotton", 700.0, "ethnic wear")
    result = Talk([material, _typed(2, "dress", "women", "Cotton Dress", 900.0, "ethnic wear")]).say("something in cotton for women under 500")
    assert [c["price_inr"] for c in _cards(result)] == [900.0]


def test_a_look_carries_its_budget_into_the_last_check() -> None:
    talk = Talk(_shop())
    talk.say("haldi outfit for women under 1500")
    result = talk.say("what should my husband wear with this")
    assert _cards(result) and all(c["_budget_inr"] == 1500 for c in _cards(result))


@pytest.mark.parametrize("message", ["sangeet ke liye kuch dikhao 5000 ke andar", "mujhe lehenga chahiye 8k tak"])
def test_a_hinglish_request_with_an_amount_is_understood(message: str) -> None:
    assert _gibberish_check_applies(True, message) is False


def test_nonsense_with_an_amount_is_still_checked() -> None:
    assert _gibberish_check_applies(True, "asdkfjhqwoiuerlkj under 5000") is True


def test_a_partner_look_that_nothing_fits_shows_labelled_options() -> None:
    rows = [r for r in _shop() if r["gender"] == "women" or r["price_inr"] >= 4000]
    talk = Talk(rows)
    talk.say("haldi outfit for women under 1500")
    result = talk.say("what should my husband wear with this")
    cards = _cards(result)
    assert cards and all(c["_over_budget"] and c["gender"] == "men" for c in cards)
    assert result["budget_cap_inr"] == 1500  # what the last check goes by when the message names no amount
    assert "₹1,500" in result["final_answer"]


def test_a_couple_request_that_nothing_fits_shows_labelled_options() -> None:
    result = Talk(_shop()).say("haldi couple outfits under 500")
    assert _cards(result) and all(c.get("_over_budget") for c in _cards(result))


def test_nearest_above_widens_until_there_is_enough() -> None:
    prices, asked = [90.0, 100.0, 140.0, 250.0, 9000.0], []

    def search(band: dict[str, float]) -> list[dict[str, Any]]:
        asked.append(band)
        high = band.get("price_max", float("inf"))
        return [{"article_id": str(p), "price_inr": p} for p in reversed(prices) if band["price_min"] <= p <= high]

    assert [i["price_inr"] for i in nearest_above(search, 100, 1)] == [140.0] and len(asked) == 1
    assert [i["price_inr"] for i in nearest_above(search, 100, 2)] == [140.0, 250.0]
    assert [i["price_inr"] for i in nearest_above(search, 100, 9)] == [140.0, 250.0, 9000.0]
    assert nearest_above(lambda band: [{"article_id": "a", "price_inr": None}], 100, 1) == []


# --- products the shopper chose ------------------------------------------------------------------------------


def test_a_product_the_shopper_styles_stays_labelled() -> None:
    talk = Talk(_shop())
    first = talk.say("lehenga for women")["retrieved_items"][0]
    assert first["price_inr"] > 1500
    result = talk.say(f"Style this {first['prod_name']} for a haldi under 1500")
    seed = next(c for c in _cards(result) if c["article_id"] == first["article_id"])
    assert seed["_over_budget"] and _unlabelled_over(result, 1500) == []


def test_a_swap_that_the_budget_does_not_allow_says_so() -> None:
    """The kept pieces count towards the budget of a swap, so none of them can be over it."""
    talk = Talk(_shop())
    talk.say("haldi outfit for women")
    talk.session["filters"] = {"price_max": 1000}
    result = talk.say("swap the jewellery in this look")
    assert _cards(result) == [] and "couldn't find another jewellery" in result["final_answer"]


def test_the_first_card_of_a_search_is_not_taken_as_chosen_when_it_is_over_budget() -> None:
    talk = Talk(_shop())
    talk.say("lehenga for women")
    result = talk.say("haldi outfit for women under 1500")
    assert _cards(result) and not [c for c in _cards(result) if c["price_inr"] > 1500]


# --- the guard ------------------------------------------------------------------------------------------------

PRICES = {"a": 900.0, "b": 5000.0}
A, B = ({"article_id": x, "price_inr": PRICES[x]} for x in "ab")


def _guard(**result: Any) -> dict[str, Any]:
    return apply_budget_guard({"new_items_this_turn": True, "budget_cap_inr": 1000.0, **result}, "ok", PRICES.get)


def test_the_guard_drops_an_empty_look_and_a_partner_seed_over_the_budget() -> None:
    out = _guard(outfit_variants=[{"seed_item": B, "complements": [B]}, {"seed_item": A, "complements": []}], partner_seed_item=B)
    assert len(out["outfit_variants"]) == 1 and out["partner_seed_item"] is None


def test_the_guard_labels_a_comparison() -> None:
    out = _guard(retrieved_items=[A, B], tool_calls=[{"compare": {"article_ids": ["a", "b"]}}])
    assert [bool(c.get("_over_budget")) for c in out["retrieved_items"]] == [False, True]


def test_every_card_carries_the_budget_for_the_similar_items_panel() -> None:
    from api.schemas import ItemSummary

    out = _guard(retrieved_items=[{**A, "prod_name": "x"}])
    assert ItemSummary.from_agent_item(out["retrieved_items"][0]).budget_inr == 1000
    assert ItemSummary.from_agent_item(dict(A)).budget_inr is None


# --- reading amounts --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "message",
    [
        "lehenga 2000 se kam nahi", "kam se kam 5000 ka lehenga", "kam se kam 5k", "starting price 2000 sarees",
        "don't show below 2000", "do not show me anything under 2000", "5000 ke aage", "budget 2000 se kam nahi hona chahiye",
        "saree with 1000-1500 butis", "outfit for batch of 1995-2005 reunion", "house warming at 1204.", "saree for 1500.",
        "size 123456789 kurta", "party for 2026", "flat 12000000 sqft venue under 0",
    ],
)  # fmt: skip
def test_a_minimum_or_a_bare_number_is_no_budget(message: str) -> None:
    assert parse_budget(message) is None


@pytest.mark.parametrize(
    ("message", "budget"),
    [
        ("kam se kam 2000 aur zyada se zyada 5000", 5000), ("2000 se zyada par 5000 se kam", 5000),
        ("minimum 2k maximum 6k", 6000), ("kurta 1000-1500", 1500), ("kurta 1000-1500 for my brother", 1500),
        ("5 se 8 hazaar", 8000), ("budjet 5000", 5000), ("bajat 5000", 5000), ("nothing fancy under 2000", 2000),
        ("saree without blouse under 3000", 3000), ("not too heavy, under 3k", 3000), ("don't want silk, under 2000", 2000),
        ("lehenga 5000 se zyada nahi", 5000), ("price range 1000-1500 only", 1500),
    ],
)  # fmt: skip
def test_the_maximum_is_read(message: str, budget: int) -> None:
    assert parse_budget(message) == budget


# --- which messages change the budget ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("message", "amount"),
    [
        ("under 2000 pls", 2000), ("under 2k please thanks", 2000), ("do you have anything under 2000?", 2000),
        ("my budget is 3000 bhai", 3000), ("yes under 2000", 2000), ("change my budget to 2000", 2000),
        ("increase budget to 5000", 5000), ("go up to 6k", 6000), ("new budget: 2500", 2500),
        ("thoda sasta, 1500 tak", 1500), ("mera budget ab 2000 hai", 2000), ("around 2k would be great", 2000),
        ("just under 2000, nothing else", 2000), ("red ones under 900", 900), ("is there anything under 2000?", 2000),
        ("lehenga under 5000, do you ship to Pune?", 5000), ("what can I return? also kurta under 900", 900),
        ("drop it to under 1000", 1000), ("a gift for my wife, delivery next week, under 3000", 3000),
        ("return gift for guests under 500", 500), ("i want to order a saree under 2000", 2000),
        ("need delivery by friday saree under 2000", 2000), ("saree under 2000 with free delivery", 2000),
        ("what return gift can i get under 500", 500), ("easy returns kurta under 1500", 1500),
        ("what is the delivery charge under 999", None), ("kya 500 se kam pe return hota hai", None),
        ("free shipping on orders under 999?", None),
        ("do you take returns under 500?", None), ("is shipping free under 999", None), ("cancel the 2000 budget", None),
        ("ignore the under 1000 thing", None), ("remove the under 1000 filter", None), ("the first one costs 3000 right?", None),
        ("is it under 500?", None), ("is this under 2000?", None), ("is the price 2000?", None), ("forget the 2k budget", None),
        ("swap the footwear, are returns free under 500?", None),
        ("anything but under 500", None), ("i have to pay 3000", None), ("can we pay 500 now", None),
    ],
)  # fmt: skip
def test_which_amounts_are_a_budget(message: str, amount: int | None) -> None:
    assert parse_budget(message) == amount


@pytest.mark.parametrize(
    ("message", "amount"),
    [
        ("drop earrings under 800", 800),
        ("ear drop style under 500", 500),
        ("clear stone earrings under 900", 900),
        ("clear bag under 1200", 1200),
        ("remove the dupatta and show lehengas under 5000", 5000),
        ("is there a saree under 2000 with free delivery?", 2000),
        ("do you have kurtas under 1500 with easy returns", 1500),
        ("kurta under 2000 and what is your return policy", 2000),
        ("is this available under 2000", 2000),
        ("are these available under 1000", 1000),
        ("what should i order under 1500", 1500),
        ("kurta without gst under 1000", 1000),
        ("no delivery charges, under 2000", 2000),
        ("under 2000 all charges included", 2000),
        ("dont cancel my budget of 2000", 2000),
        ("don't forget the 2000 budget", 2000),
        ("cancel the earlier search and show kurtas under 999", 999),
        ("anything but black under 2000", 2000),
        ("i can pay upto 3000 online", 3000),
        ("do you have return favours under 300?", 300),
        ("what is a good ring exchange outfit under 10000", 10000),
        ("is there anything for an exchange ceremony under 3000", 3000),
        ("how about a lehenga under 5000 with cod", 5000),
        ("kya 2000 ke andar saree cod pe milegi", 2000),
        ("do you deliver sarees under 2000 to pune", 2000),
        ("any item under 500", 500),
        ("party style under 1500", 1500),
        ("which model under 3000", 3000),
        ("this was nice, something like it under 1200", 1200),
        ("drop the budget to 1500", 1500),
        ("i can pay 3000 for a kurta", 3000),
        ("कुर्ता under 500 return", 500),
    ],
)
def test_a_request_keeps_its_budget_whatever_else_it_mentions(message: str, amount: int) -> None:
    assert parse_budget(message) == amount


@pytest.mark.parametrize("word", sorted(_ABOUT_TERMS | {"cancel", "ignore", "forget", "undo", "scrap", "remove", "drop", "clear"}))
def test_no_single_word_takes_the_budget_from_a_request(word: str) -> None:
    # "1500 discount" and "1500 items" are other amounts, by older rules.
    after = [] if word in {"coupon", "discount", "items", "products"} else [f"kurta under 1500 {word}"]
    for message in (f"{word} kurta under 1500", f"is there a {word} saree for under 1500", *after):
        assert parse_budget(message) == 1500, message


@pytest.mark.parametrize(
    "message",
    [
        "free delivery below 500?",
        "returns allowed under 500?",
        "cod available under 3000?",
        "can i return items under 500?",
        "500 ka refund kab aayega",
        "is the discount 500 max?",
        "what are the delivery charges under 999",
        "clear the 2000 limit",
        "please remove my budget of 2000",
        "is it still under 500?",
        "that one costs around 3000",
        "are these below 1000?",
    ],
)
def test_questions_about_terms_and_shown_products_are_no_budget(message: str) -> None:
    assert parse_budget(message) is None


@pytest.mark.parametrize(
    ("message", "amount"),
    [
        ("make it 1000", 1000), ("1500", 1500), ("ok 1,500 then", 1500), ("sorry, 2500", 2500), ("reduce it to 1000", 1000),
        ("lower it to 1000", 1000), ("i can stretch to 4000", 4000), ("let me do 3000", 3000), ("2000 bhai", 2000), ("100000", 100000),
        ("more than 2000", None), ("at least 2000", None), ("above 2000", None), ("size 100", None), ("make it 42", None),
        ("2027", None), ("1000 2000", None), ("make it 1000 pieces", None), ("make it blue", None), ("560034", None),
        ("110001", None), ("9999999", None), ("98765", None), ("14999", 14999), ("12500", 12500), ("क्या 500 वापस होगा", None), ("", None),
    ],
)  # fmt: skip
def test_a_plain_number_replaces_a_budget_that_is_in_force(message: str, amount: int | None) -> None:
    assert replacement(message) == amount


@pytest.mark.parametrize(
    ("first", "change", "later", "cap"),
    [
        ("kurta for women under 5000", "change my budget to 1000", "in blue", 1000),
        ("lehenga for women under 5000", "budget 1000 bhai", "in red", 1000),
        ("kurta for women under 5000", "reduce it to 1000", "lehenga for women", 1000),
        ("lehenga for women", "red ones under 900", "kurta for women", 900),
    ],
)
def test_a_changed_budget_holds_for_later_messages(first: str, change: str, later: str, cap: int) -> None:
    talk = Talk(_shop())
    talk.say(first)
    talk.say(change)
    result = talk.say(later)
    assert _cards(result) and _unlabelled_over(result, cap) == []
    assert talk.session["filters"]["price_max"] == cap


@pytest.mark.parametrize("question", ["swap the footwear, are returns free under 500?", "is it under 500?"])
def test_a_question_after_a_look_saves_no_budget(question: str) -> None:
    talk = Talk(_shop())
    talk.say("haldi outfit for women")
    talk.say(question)
    assert not (talk.session["filters"] or {}).get("price_max")


def test_a_plain_number_replaces_the_budget_in_the_conversation() -> None:
    talk = Talk(_shop())
    assert _cards(talk.say("kurta for women under 5000"))
    cards = _cards(talk.say("make it 1000"))
    assert cards and all(c["price_inr"] <= 1000 for c in cards)
    assert talk.session["filters"]["price_max"] == 1000
    result = talk.say("lehenga for women")
    assert _cards(result) and _unlabelled_over(result, 1000) == []


def test_an_amount_alone_searches_for_the_last_request() -> None:
    talk = Talk(_shop())
    talk.say("handloom kurta for women under 5000")
    talk.queries.clear()
    assert _cards(talk.say("under 1000"))
    assert talk.queries and all("handloom" in q for q in talk.queries)


def test_repeating_the_request_may_show_products_seen_before() -> None:
    """They match the request and fit the new budget: leaving them out would hide the best answers."""
    talk = Talk([_row(i, "libas", "women", f"{n} Kurta", 400.0, "Blue") for i, n in enumerate(_NAMES)])
    first, again = (_cards(talk.say(m)) for m in ("kurta for women", "under 500"))
    assert first and [c["article_id"] for c in first] == [c["article_id"] for c in again]


def test_an_amount_in_a_question_is_no_budget() -> None:
    talk = Talk(_shop())
    talk.say("lehenga for women")
    assert _cards(talk.say("do you take returns under 500?")) == []
    cards = _cards(talk.say("kurta for women"))
    assert cards and not any(c.get("_over_budget") for c in cards)


def test_a_colour_with_a_budget_searches() -> None:
    talk = Talk(_shop())
    talk.say("kurta for women")
    cards = _cards(talk.say("red ones under 1000"))
    assert cards and {c["product_type"] for c in cards} == {"kurta"} and all(c["price_inr"] <= 1000 for c in cards)


def test_a_colour_with_a_budget_searches_for_that_colour() -> None:
    talk = Talk(_shop())
    talk.say("kurta for women")
    talk.queries.clear()
    talk.say("red ones under 1000")
    assert talk.queries and all("red" in q for q in talk.queries)


def test_a_comparison_with_an_amount_stays_a_comparison() -> None:
    talk = Talk(_shop())
    shown = [c["article_id"] for c in _cards(talk.say("kurta for women"))][:2]
    talk.queries.clear()
    result = talk.say("compare the first two, i want to stay under 1000")
    assert talk.queries == [] and [c["article_id"] for c in _cards(result)] == shown
    assert _unlabelled_over(result, 1000) == []


def test_a_plain_number_without_a_budget_is_no_budget() -> None:
    talk = Talk(_shop())
    talk.say("kurta for women")
    talk.say("1500")
    assert not (talk.session["filters"] or {}).get("price_max")


def test_the_budget_in_force() -> None:
    says = [{"role": "user", "content": x} for x in ("kurta under 3000", "do you take returns under 500?")]
    assert _session_budget({"messages": says}) == 3000  # only the messages know it
    assert _session_budget({"messages": says, "filters": {"price_max": 2000}}) == 2000
    assert _session_budget({"messages": says, "filters": {"price_max": 2000}}, 1500) == 1500
    assert _session_budget({"messages": says[1:]}) is None
    assert _session_budget({"messages": [*says, {"role": "user", "content": "make it under 1k"}]}) == 1000


def test_the_shoppers_own_garment_stays_when_only_the_budget_changes() -> None:
    talk = Talk(_shop())
    seed = next(c for c in talk.say("haldi outfit for women")["retrieved_items"] if c["_role"] == "seed")
    talk.session.update(anchor_is_owned=True, anchor_article_id=seed["article_id"])
    looks = talk.say("under 2000")["outfit_variants"]
    assert {v["seed_item"]["article_id"] for v in looks} == {seed["article_id"]}


def test_the_nearest_options_keep_the_colour_when_there_are_some() -> None:
    rows = [_row(1, "libas", "women", "Kurta one", 700.0, "Blue"), _row(2, "fashor", "women", "Kurta two", 900.0, "Red")]
    assert [c["price_inr"] for c in _cards(Talk(rows).say("red kurta for women under 500"))] == [900.0]


def test_the_nearest_search_steps_up_far_enough_for_a_very_small_budget() -> None:
    """With 100 as the budget, the cheap products are 25 times as much: still a narrow band, not everything."""
    asked = []
    nearest_above(lambda band: asked.append(band.get("price_max")) or [], 100, 5)
    assert asked[-1] is None and max(a for a in asked if a) >= 4000
    assert all(b <= 2 * a for a, b in zip(asked, asked[1:-1], strict=False))


def test_the_reply_makes_no_claim_about_the_whole_catalogue() -> None:
    items = [{"price_inr": 1799.0}, {"price_inr": 1299.0}]
    text = over_budget_reply(items, 1000)
    assert "₹1,000" in text and "₹1,299" in text and "over budget" in text and "cheapest" not in text
    assert "look within ₹1,000" in over_budget_reply(items, 1000, look=True)


@pytest.mark.parametrize("message", ["show 2026 only", "size 100 max", "pincode 110001 only", "under 98765432100"])
def test_years_sizes_and_codes_are_no_budget(message: str) -> None:
    assert parse_budget(message) is None


def test_a_missing_colour_is_replaced_within_the_budget_before_anything_over_it_is_shown() -> None:
    rows = [_row(i, "fashor", "women", f"Kurta {i}", 900.0, "Red") for i in range(2, 200)]  # more than a search returns
    rows.append(_row(1, "libas", "women", "Kurta one", 400.0, "Blue"))
    assert [c["price_inr"] for c in _cards(Talk(rows).say("red kurta for women under 500"))] == [400.0]


def test_a_look_that_does_not_fit_says_look() -> None:
    result = Talk(_shop()).say("haldi outfit for women under 200")
    assert "look within ₹200" in result["final_answer"]


@pytest.mark.parametrize(
    ("message", "amount"),
    [
        # describing the price of what is wanted
        ("show me a saree that costs under 2000", 2000),
        ("i want something that costs under 500", 500),
        ("a lehenga that costs below 8000", 8000),
        ("suggest a saree that is priced under 3000", 3000),
        ("looking for one that costs under 1500", 1500),
        ("earrings, the one that was under 500", 500),
        ("the lehenga that costs around 5000", 5000),
        ("i want one that was around 3000", 3000),
        ("something that costs about 1500", 1500),
        ("i want a lehenga and it costs around 5000 max", 5000),
        ("anything, as long as it costs around 2000", 2000),
        ("forget the 2k max", None),
        ("remove the 5000 max", None),
        ("that one costs around 2000", None),
        ("this costs about 1500", None),
        ("the second one was around 3000", None),
        # "drop" and "clear" as product words
        ("pearl drop under 500", 500),
        ("ear drop under 500", 500),
        ("tear drop under 700 earrings", 700),
        ("gold drop under 1000", 1000),
        ("kurta with cold shoulder drop under 900", 900),
        ("sandals in clear under 900", 900),
        # a request that only mentions the terms
        ("products under 500 on discount", 500),
        ("any items under 500 on discount", 500),
        ("items under 700 cash on delivery", 700),
        ("what can i get under 1000 cash on delivery", 1000),
        # still not a budget
        ("that one costs 2000", None),
        ("it was 1500 last week", None),
        ("drop the 2000 budget", None),
        ("drop my budget of 2000", None),
        ("clear the under 1000 filter", None),
        ("free delivery below 500?", None),
        ("for items under 500 is delivery free", None),
        ("do products under 500 have cash on delivery", None),
        ("is delivery free on items under 500", None),
        # product codes
        ("order id 4821 max", None),
        ("style no. around 2450", None),
        ("article number up to 4821", None),
    ],
)
def test_ordinary_wordings_around_terms_drops_and_prices(message: str, amount: int | None) -> None:
    assert parse_budget(message) == amount
