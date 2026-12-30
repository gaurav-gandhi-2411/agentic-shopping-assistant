"""What the shopper sees with a budget: no card above it without a label, and never an empty answer.

evals/budget/ACCEPTANCE.md, conditions 3 and 4. Hermetic: synthetic catalogue, scripted model, no network.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api.deps as deps
from api.budget_guard import apply_budget_guard
from api.main import app
from api.schemas import ItemSummary
from src.agents.outfit.composer import compose_outfit
from src.agents.outfit.partner import compose_partner_look
from tests.test_outfit_budget_composition import _item, _Stub
from tests.test_plain_search_postprocess_graph import _LLM, _row, _run
from tests.test_ws_empty_reply import _deps, _NormalLLM, _use_result  # noqa: F401

STORES = ("libas", "fashor", "tjori", "vastramay", "kisah")


def _rows(prices: list[float], colour: str = "Blue") -> list[dict]:
    return [
        _row(i, STORES[i % 5], "women", f"Kurta design {i}", p, colour) for i, p in enumerate(prices)
    ]


# --- plain search -------------------------------------------------------------------------------------


def test_a_budget_in_thousands_limits_the_cards() -> None:
    items = _run(_rows([900.0 + 250 * i for i in range(14)]), "kurta under 2k")["retrieved_items"]
    assert items and all(i["price_inr"] <= 2000 and not i.get("_over_budget") for i in items)


def test_nothing_fits_shows_the_nearest_options_labelled() -> None:
    prices = [9000.0, 1500.0, 7000.0, 1600.0, 1700.0, 1800.0, 1900.0, 5000.0]
    res = _run(_rows(prices), "kurta under 1k")
    items = res["retrieved_items"]
    assert [i["price_inr"] for i in items] == [1500.0, 1600.0, 1700.0, 1800.0, 1900.0]
    assert all(i["_over_budget"] for i in items)
    assert "₹1,000" in res["final_answer"] and "over budget" in res["final_answer"].lower()
    assert "₹1,500" in res["final_answer"]


def test_a_product_within_the_budget_deep_in_the_list_comes_before_the_nearest_options() -> None:
    nightwear = [
        _row(i, STORES[i % 5], "women", f"Cotton night dress {i}", 800.0, "Pink") for i in range(25)
    ]
    rows = [*nightwear, _row(30, "libas", "women", "Silk Anarkali Kurta", 900.0, "Pink")]
    items = _run(rows, "kurta for sangeet for women under 1k")["retrieved_items"]
    assert [i["display_name"] for i in items] == ["Silk Anarkali Kurta"]
    assert not items[0].get("_over_budget")


def test_the_model_does_not_write_the_reply_when_nothing_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    prompts: list[str] = []
    monkeypatch.setattr(_LLM, "generate", lambda self, prompt, system=None, **kw: prompts.append(prompt) or "x")
    _run(_rows([1500.0, 1600.0]), "kurta under 1k")
    assert not [p for p in prompts if "₹1,500" in p or "1500" in p]


def test_a_card_that_fits_is_preferred_to_the_asked_colour() -> None:
    rows = _rows([5000.0], "Red") + [
        _row(10 + i, STORES[i], "women", f"Plain kurta {i}", 1500.0 + i, "Blue") for i in range(3)
    ]
    items = _run(rows, "red kurta for women under 2000")["retrieved_items"]
    assert items and all(i["price_inr"] <= 2000 for i in items)


def test_no_matching_product_at_any_price_is_still_an_honest_empty_answer() -> None:
    res = _run(_rows([1500.0]), "zzqqxx footwear for men under 1k")
    assert not [i for i in res["retrieved_items"] if not i.get("_over_budget") and i["price_inr"] > 1000]
    assert res["final_answer"]


# --- looks --------------------------------------------------------------------------------------------


def _expensive() -> _Stub:
    anchors = [
        _item("a1", "Pink Embroidered Lehenga Choli Set", "lehenga", 9000),
        _item("a2", "Gold Sequin Lehenga", "lehenga", 4000),
        _item("a3", "Silk Lehenga Skirt Set", "lehenga", 6000),
    ]
    return _Stub(anchors, [], [])


def test_a_look_without_an_affordable_anchor_names_the_nearest() -> None:
    look = compose_outfit(pd.DataFrame(), _expensive(), occasion_slug="sangeet", gender="women", budget_inr=1000)
    assert look["seed_item"] is None
    assert [i["price_inr"] for i in look["nearest_over_budget"]] == [4000, 6000, 9000]


def test_a_partner_look_finds_an_affordable_seed_deep_in_the_list() -> None:
    many = [_item(f"m{i}", f"Silk Kurta Set {i}", "kurta", 9000 + i, gender="men") for i in range(40)]
    cheap = _item("cheap", "Cotton Kurta Set", "kurta", 1200, gender="men")
    stub = _Stub([*many, cheap], [], [])
    frame = pd.DataFrame([{**cheap, "facets": {"product_type_name": "kurta", "colour_group_name": "Pink"}}])
    anchor = _item("a", "Pink Lehenga", "lehenga", 1000)
    look = compose_partner_look(
        frame, stub, anchor_item=anchor, occasion_slug="sangeet", partner_gender="men", budget_inr=2000
    )
    assert look["seed_item"]["article_id"] == "cheap"


def _lehengas(prices: list[float]) -> list[dict]:
    rows = []
    for i, price in enumerate(prices):
        row = _row(i, STORES[i % 5], "women", f"Silk Embroidered Lehenga Choli {i}", price, "Pink")
        row["detail_desc"] = "festive embroidered lehenga choli"
        row["product_type_name"] = row["facets"]["product_type_name"] = "lehenga"
        rows.append(row)
    return rows


def test_an_outfit_request_that_nothing_fits_is_not_an_empty_answer() -> None:
    res = _run(_lehengas([9000.0, 5000.0, 7000.0]), "sangeet outfit for women under 1k")
    items = res["retrieved_items"]
    assert [i["price_inr"] for i in items] == [5000.0, 7000.0, 9000.0] and res["new_items_this_turn"]
    assert all(i["_over_budget"] for i in items)
    assert "₹1,000" in res["final_answer"] and "₹5,000" in res["final_answer"]


# --- the guard where cards are sent -------------------------------------------------------------------

PRICES = {"a": 900.0, "b": 5000.0, "c": 1000.0}


def _card(aid: str, price: float, **extra: Any) -> dict:
    return {"article_id": aid, "display_name": aid, "price_inr": price, "image_url": "https://x/i.jpg", **extra}


def _guard(result: dict, message: str = "kurta under 1k") -> dict:
    return apply_budget_guard({"new_items_this_turn": True, **result}, message, PRICES.get)


def test_the_guard_uses_the_catalogue_price_not_the_one_on_the_card() -> None:
    out = _guard({"retrieved_items": [_card("a", 900.0), _card("b", 100.0), _card("c", 1000.0)]})
    assert [i["article_id"] for i in out["retrieved_items"]] == ["a", "c"]


def test_the_guard_removes_a_card_the_catalogue_does_not_know() -> None:
    assert _guard({"retrieved_items": [_card("ghost", 10.0)]})["retrieved_items"] == []


def test_the_guard_covers_every_list_of_cards() -> None:
    a, b = _card("a", 900.0), _card("b", 5000.0)
    out = _guard({
        "retrieved_items": [a, b],
        "outfit_variants": [{"seed_item": a, "complements": [b]}, {"seed_item": b, "complements": [a]}],
        "more_options": [b, a],
        "partner_retrieved_items": [a, b],
        "partner_seed_item": a,
        "partner_complements": [b],
    })  # fmt: skip
    assert [i["article_id"] for i in out["retrieved_items"]] == ["a"]
    assert [i["article_id"] for i in out["more_options"]] == ["a"]
    assert [i["article_id"] for i in out["partner_retrieved_items"]] == ["a"]
    assert out["partner_complements"] == []
    assert out["outfit_variants"][0]["complements"] == []
    assert out["outfit_variants"][1]["seed_item"] is None


def test_the_guard_keeps_a_labelled_option_and_labels_a_chosen_product() -> None:
    near = _card("b", 5000.0, _over_budget=True)
    chosen = _card("b", 5000.0, _role="seed", _chosen=True)
    assert _guard({"retrieved_items": [near]})["retrieved_items"] == [{**near, "_budget_inr": 1000}]
    kept = _guard({"retrieved_items": [chosen]})["retrieved_items"]
    assert kept[0]["_over_budget"] is True


def test_a_wrong_label_is_taken_off() -> None:
    out = _guard({"retrieved_items": [_card("a", 900.0, _over_budget=True)]})
    assert not out["retrieved_items"][0]["_over_budget"]


def test_the_guard_leaves_the_shoppers_own_garment_alone() -> None:
    own = _card("ghost", 0.0, _owned=True)
    assert _guard({"retrieved_items": [own]})["retrieved_items"] == [own]


def test_an_earlier_budget_counts_when_the_step_carried_it() -> None:
    out = _guard({"retrieved_items": [_card("b", 5000.0)], "budget_cap_inr": 2000.0}, "in blue")
    assert out["retrieved_items"] == []


def test_the_message_wins_over_a_looser_carried_budget() -> None:
    out = _guard({"retrieved_items": [_card("b", 5000.0)], "budget_cap_inr": 9000.0}, "kurta under 1k")
    assert out["retrieved_items"] == []


def test_without_a_budget_nothing_changes() -> None:
    result = {"retrieved_items": [_card("b", 5000.0), _card("ghost", 1.0)], "new_items_this_turn": True}
    assert apply_budget_guard(result, "blue kurta", PRICES.get) is result


def test_cards_from_an_earlier_turn_are_not_touched() -> None:
    result = {"retrieved_items": [_card("b", 5000.0)], "new_items_this_turn": False}
    assert apply_budget_guard(result, "why under 1k?", PRICES.get)["retrieved_items"]


# --- what is sent ---------------------------------------------------------------------------------------


def test_the_label_is_part_of_the_card() -> None:
    assert ItemSummary.from_agent_item(_card("b", 5000.0, _over_budget=True)).over_budget is True
    assert ItemSummary.from_agent_item(_card("a", 900.0)).over_budget is False


OVER = {
    "retrieved_items": [
        {**_card("a", 900.0), "prod_name": "Fits"},
        {**_card("b", 900.0), "prod_name": "Too dear"},
    ],
    "new_items_this_turn": True,
    "tool_calls": [{"search": {}}],
    "filters": {},
    "final_answer": "Here.",
    "current_plan": None,
}


@pytest.fixture
def _catalogue(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = pd.DataFrame({"article_id": list(PRICES), "price_inr": list(PRICES.values())})
    monkeypatch.setattr(deps, "get_catalogue_df", lambda: frame)
    monkeypatch.setattr(deps, "_llm", _NormalLLM(), raising=False)
    _use_result(monkeypatch, OVER)


def test_the_rest_answer_is_guarded(_catalogue: None) -> None:
    body = TestClient(app).post("/chat", json={"message": "kurta under 1k"}).json()
    assert [i["article_id"] for i in body["items"]] == ["a"]


def test_the_stream_is_guarded(_catalogue: None) -> None:
    with TestClient(app).websocket_connect("/chat/stream") as ws:
        ws.send_json({"type": "user_message", "message": "kurta under 1k"})
        frames = []
        while not frames or frames[-1]["type"] not in ("done", "error"):
            frames.append(ws.receive_json())
    cards = [f for f in frames if f["type"] == "items"]
    assert [i["article_id"] for i in cards[0]["items"]] == ["a"]
