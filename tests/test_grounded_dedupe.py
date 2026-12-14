"""Grounded rendering must not print an item's name twice (live check 2026-12-14, PR #148).

Fixtures are the live failures: the model names the item descriptively ("the Off-White Sherwani
from Azania") and puts the id token right after it, so the renderer appended the catalogue title
and price again. Hermetic: no LLM, no network.
"""

from __future__ import annotations

from typing import Any

import pytest

from src.agents.grounded_render import ground_reply


def _item(article_id: str, name: str, price: float) -> dict[str, Any]:
    return {"article_id": article_id, "display_name": name, "prod_name": name, "price_inr": price}


SHERWANI = [
    _item("A", "Off-White Sherwani | Azania", 47284.0),
    _item("B", "White Sherwani | TULA", 62036.0),
]
BLAZER = [
    _item("A", "White Solid Blazer | Wyre", 6599.0),
    _item("B", "Men's's Navy Blue Solid Lachka Imported Suiting Blazer", 4949.0),
]
KURTA = [
    _item("A", "Aquamarine Blue Self Textured Cotton Blend Kurta | The Kurta Company", 787.0),
    _item("B", "Men Blue Floral Kurta", 1249.0),
]
SHIRTS = [
    _item("A", "Peacock Blue Solid Slim Fit Formal Shirt | Metal", 1078.0),
    _item("B", "Black Solid Slim Fit Formal Shirt | Metal", 1078.0),
]


def test_sherwani_named_descriptively_then_token_prints_name_once() -> None:
    raw = (
        "the Off‑White Sherwani from Azania [item:A] at [price:A] pairs with "
        "a crisp white sherwani from TULA [item:B] at [price:B] for contrast."
    )
    out = ground_reply(raw, SHERWANI).text
    assert out == (
        "the Off‑White Sherwani from Azania at ₹47,284 pairs with "
        "a crisp white sherwani from TULA at ₹62,036 for contrast."
    )


def test_sherwani_comma_before_token() -> None:
    raw = "the elegant off‑white sherwani from Azania, [item:A] at [price:A], is a classic."
    out = ground_reply(raw, SHERWANI).text
    assert out == "the elegant off‑white sherwani from Azania at ₹47,284, is a classic."


def test_typed_name_with_no_price_token_gets_only_the_catalogue_price() -> None:
    raw = "the elegant off‑white sherwani from Azania [item:A] is a classic."
    out = ground_reply(raw, SHERWANI).text
    assert out == "the elegant off‑white sherwani from Azania (₹47,284) is a classic."


def test_blazer_descriptive_name_not_repeated() -> None:
    raw = "If you want depth, the navy blue suit blazer [item:B] at [price:B] adds colour."
    out = ground_reply(raw, BLAZER).text
    assert out == "If you want depth, the navy blue suit blazer at ₹4,949 adds colour."
    assert "Lachka" not in out


def test_repeated_item_in_one_sentence_names_it_once() -> None:
    raw = "The cheapest option is the [item:A] at [price:A] – just [item:A] at [price:A]."
    out = ground_reply(raw, KURTA).text
    assert out == (
        "The cheapest option is the Aquamarine Blue Self Textured Cotton Blend Kurta at "
        "₹787 – just ₹787."
    )


def test_equal_prices_listed_once() -> None:
    raw = "the [item:A] and the [item:B] are both priced at [price:A] and [price:B] respectively."
    out = ground_reply(raw, SHIRTS).text
    assert out == (
        "the Peacock Blue Solid Slim Fit Formal Shirt and the Black Solid Slim Fit Formal Shirt "
        "are both priced at ₹1,078 each."
    )


def test_different_prices_still_listed_separately() -> None:
    raw = "the [item:A] and the [item:B] cost [price:A] and [price:B] respectively."
    items = [SHERWANI[0], SHERWANI[1]]
    out = ground_reply(raw, items).text
    assert "₹47,284 and ₹62,036 respectively" in out


# ---- the wrong-item guards must keep working next to the dedupe ----


def test_price_of_another_item_after_a_typed_name_is_still_dropped() -> None:
    raw = "Take the white sherwani from TULA [item:B] at [price:A]. Pick one."
    result = ground_reply(raw, SHERWANI)
    assert "₹47,284" not in result.text
    assert "price_wrong_item:A" in result.flags


@pytest.mark.parametrize(
    "raw",
    [
        "Try the red kurta [item:B] at [price:B].",  # one shared word only: not a description of B
        "Try the elegant look [item:A] at [price:A].",  # nothing in common with the title
    ],
)
def test_loose_prose_before_a_token_still_gets_the_catalogue_name(raw: str) -> None:
    items = [SHERWANI[0], _item("B", "Men Blue Floral Kurta", 1249.0)]
    out = ground_reply(raw, items).text
    name = "Off-White Sherwani" if "[item:A]" in raw else "Men Blue Floral Kurta"
    assert name in out
