"""Verifier round 3, finding C: a [price:K] binds to an ITEM ID, never to name text.

The sets and sentences are the verifier's (verify148b C1-C4) plus a seeded random property test over
item sets with identical names, nested names (prefixes) and unpriced items.
"""

from __future__ import annotations

import random
from typing import Any

import pytest

from src.agents.grounded_render import ground_reply
from src.agents.grounded_stream import StreamGrounder

S1 = [
    {"article_id": "1", "prod_name": "Blue Cotton Kurta", "price_inr": 1499},
    {"article_id": "2", "prod_name": "Brown Linen Shirt", "price_inr": 1299},
]
S5 = [
    {"article_id": "1", "prod_name": "Cotton Kurta", "price_inr": 999},
    {"article_id": "2", "prod_name": "Cotton Kurta", "price_inr": 1499},
]
S6 = [
    {"article_id": "1", "prod_name": "Kurta", "price_inr": 799},
    {"article_id": "2", "prod_name": "Cotton Kurta", "price_inr": 999},
    {"article_id": "3", "prod_name": "Blue Cotton Kurta Set", "price_inr": 1999},
]
S7 = [
    {"article_id": "1", "prod_name": "Silk Dupatta", "price_inr": None},
    {"article_id": "2", "prod_name": "Wool Scarf", "price_inr": 0},
    {"article_id": "3", "prod_name": "Plain Cap", "price_inr": -5},
]
S10 = [
    {"article_id": "1", "prod_name": "Cotton Kurta (Blue)", "price_inr": 999},
    {"article_id": "2", "prod_name": "Cotton Kurta (Red)", "price_inr": 1499},
]
S11 = [
    {"article_id": "1", "prod_name": "Linen Shirt", "price_inr": 999},
    {"article_id": "2", "prod_name": "Linen Shirt Set", "price_inr": 1999},
    {"article_id": "3", "prod_name": "Silk Saree", "price_inr": 4999},
]


def run(text: str, items: list[dict[str, Any]], user: str = "") -> Any:
    return ground_reply(text, items, user_text=user)


@pytest.mark.parametrize(
    ("items", "text"),
    [
        (S1, "[item:2] at [price:1]."),
        (S1, "Compare [item:1] at [price:2] with [item:2] at [price:1]."),
        (S1, "[price:2] for [item:1]."),
        (S1, "[price:2] and [item:1]."),
        (S1, "For [price:2] get [item:1]."),
        (S1, "[item:1] ([price:2]) is nice."),
        (S1, "[item:1] and [item:2] cost [price:2] and [price:1] respectively."),
        (S1, "Pick [item:2] [price:1]!"),
        (S1, "[item:1] at [price:2]."),
        (S5, "[item:1] at [price:2]."),
        (S5, "[item:2] at [price:1]."),
        (S5, "Cotton Kurta [item:1] at [price:2]."),
        (S5, "[item:1] ([price:2]) is nice."),
        (S5, "[price:2] for [item:1]."),
        (S5, "[item:1] and [item:2] cost [price:2] and [price:1] respectively."),
        (S6, "[item:1] at [price:2]."),
        (S6, "[item:2] at [price:1]."),
        (S6, "[item:2] at [price:3]."),
        (S6, "[item:1] [item:2] at [price:1]."),
        (S6, "[item:1] and [item:2] at [price:1]."),
        (S10, "[item:1] at [price:2]."),
        (S10, "[item:2] at [price:1]."),
        (S11, "[item:1] at [price:2]."),
        (S11, "Linen Shirt [item:1] at [price:2]."),
        (S11, "[item:2] at [price:1]."),
    ],
)
def test_a_price_token_bound_to_another_item_is_dropped_whatever_the_names(
    items: list[dict[str, Any]], text: str
) -> None:
    out = run(text, items)
    assert out.replaced and any(f.startswith("price_wrong_item") for f in out.flags), (
        out.text,
        out.flags,
    )


def test_cross_sentence_bare_price_binds_to_the_last_named_item() -> None:
    for text, ok in [
        ("Go for [item:2]. It is [price:2].", True),
        ("Go for [item:2]. It is [price:1].", False),
        ("[item:2] is a pick. [price:1] is the price.", False),
    ]:
        out = run(text, S1)
        assert ("It is" in out.text or "is the price" in out.text) == ok, (text, out.text)


@pytest.mark.parametrize(
    ("items", "text", "expected"),
    [
        (
            S1,
            "[item:1] and [item:2] cost [price:1] and [price:2] respectively.",
            "Blue Cotton Kurta and Brown Linen Shirt cost ₹1,499 and ₹1,299 respectively.",
        ),
        (
            S5,
            "[item:1] and [item:2] cost [price:1] and [price:2] respectively.",
            "Cotton Kurta and Cotton Kurta cost ₹999 and ₹1,499 respectively.",
        ),
        (
            S1,
            "Pick [item:1] or [item:2]: [price:1] vs [price:2].",
            "Pick Blue Cotton Kurta or Brown Linen Shirt: ₹1,499 vs ₹1,299.",
        ),
        (
            S1,
            "Under budget: [price:1] and [price:2] for [item:1] and [item:2].",
            "Under budget: ₹1,499 and ₹1,299 for Blue Cotton Kurta and Brown Linen Shirt.",
        ),
        (
            S1,
            "[item:1] costs [price:1] while [item:2] costs [price:2].",
            "Blue Cotton Kurta costs ₹1,499 while Brown Linen Shirt costs ₹1,299.",
        ),
        (S7, "Try [item:1], [item:2], [item:3].", "Try Silk Dupatta, Wool Scarf, Plain Cap."),
        (
            S6,
            "Try [item:1], [item:2], [item:3].",
            "Try Kurta (₹799), Cotton Kurta (₹999), Blue Cotton Kurta Set (₹1,999).",
        ),
    ],
)
def test_correct_bindings_render(items: list[dict[str, Any]], text: str, expected: str) -> None:
    out = run(text, items)
    assert out.text == expected and not out.replaced, (out.text, out.flags)


def test_identical_names_are_told_apart_by_a_colour_tag_when_they_differ() -> None:
    out = run("Try [item:1] or [item:2].", S10)
    assert out.text == "Try Cotton Kurta – Blue (₹999) or Cotton Kurta – Red (₹1,499)."


def test_typed_price_is_not_doubled_and_a_contradicting_one_drops_the_sentence() -> None:
    assert run("[item:1] is ₹1,499.", S1).text == "Blue Cotton Kurta is ₹1,499."
    assert run("Try [item:1] (₹1,499) now.", S1).text == "Try Blue Cotton Kurta (₹1,499) now."
    out = run("[item:1] is ₹1,299.", S1)  # item 2's price typed next to item 1
    assert out.replaced


def test_an_invented_colour_is_not_kept_as_the_items_label() -> None:
    assert run("Pink Silk Saree [item:3].", S11).text == "Silk Saree (₹4,999)."
    assert run("Blue Cotton Kurta [item:2] is plain.", S6).text == "Cotton Kurta (₹999) is plain."


def test_a_comma_list_of_unpriced_items_renders_without_a_false_name_mismatch() -> None:
    out = run("Try [item:1], [item:2], [item:3].", S7)
    assert not out.replaced and "name_mismatch" not in " ".join(out.flags)


def test_another_items_name_typed_before_a_token_still_fails_closed() -> None:
    assert any(f.startswith("name_mismatch") for f in run("Brown Linen Shirt [item:1].", S1).flags)
    assert any(f.startswith("name_mismatch") for f in run("Kurta [item:3] is a set.", S6).flags)


def test_the_stream_binds_prices_to_ids_too() -> None:
    for text, kept in [
        ("Compare [item:1] at [price:1] with [item:2] at [price:2].", True),
        ("Compare [item:1] at [price:2] with [item:2] at [price:1].", False),
        ("Go for [item:2]. It is [price:1].", False),
    ]:
        g = StreamGrounder(S1, hold_sentences=True)
        pieces = [p for ch in (text[i : i + 5] for i in range(0, len(text), 5)) for p in g.feed(ch)]
        pieces += g.finish()
        out = "".join(pieces)
        assert ("₹1,299" in out and "₹1,499" in out) == kept or "It is" not in out, (text, out)
        if not kept:
            assert "price_wrong_item" in " ".join(g.flags)


# ---------------------------------------------------------------- property: random sets, random order

_NAMES = [
    "Cotton Kurta",
    "Cotton Kurta Set",
    "Linen Shirt",
    "Linen Shirt Set",
    "Silk Saree",
    "Kurta",
    "Blue Cotton Kurta",
    "Cotton Kurta",
    "Linen Shirt",
    "Kurta Set",
]
_PRICES = [None, 0, 499, 999, 1499, 999, 1999, 1499]


def _random_items(rng: random.Random) -> list[dict[str, Any]]:
    n = rng.randint(2, 4)
    return [
        {
            "article_id": str(i + 1),
            "prod_name": rng.choice(_NAMES),
            "price_inr": rng.choice(_PRICES),
        }
        for i in range(n)
    ]


def _price_text(item: dict[str, Any]) -> str | None:
    p = item["price_inr"]
    return f"₹{p:,.0f}" if isinstance(p, (int, float)) and p > 0 else None


def test_property_no_output_pairs_a_price_with_a_different_item_id_than_the_token_binding() -> None:
    rng = random.Random(42)
    checked = 0
    for _ in range(300):
        items = _random_items(rng)
        ids = [it["article_id"] for it in items]
        by = {it["article_id"]: it for it in items}
        a, b, c, d = (rng.choice(ids) for _ in range(4))
        # one pair: only the diagonal may survive
        out = run(f"[item:{a}] at [price:{b}].", items)
        if a != b:
            assert out.replaced, (items, a, b, out.text)
        elif _price_text(by[a]):
            assert not out.replaced and _price_text(by[a]) in out.text, (items, a, out.text)
        else:
            assert out.replaced, (items, a, out.text)  # no catalogue price to print
        # two pairs in one sentence: any crossed pair drops the whole sentence
        out2 = run(f"[item:{a}] at [price:{b}] and [item:{c}] at [price:{d}].", items)
        if a != b or c != d:
            assert out2.replaced, (items, a, b, c, d, out2.text)
        # respectively-list: only the same id order survives
        x, y = rng.choice(ids), rng.choice(ids)
        out3 = run(
            f"[item:{a}] and [item:{c}] cost [price:{x}] and [price:{y}] respectively.", items
        )
        if (x, y) != (a, c):
            assert out3.replaced or "respectively" not in out3.text, (items, a, c, x, y, out3.text)
        # a bare price in the next sentence must match the item named before it
        out4 = run(f"Go for [item:{a}]. It is [price:{b}].", items)
        if a != b:
            assert "It is" not in out4.text, (items, a, b, out4.text)
        checked += 1
    assert checked == 300
