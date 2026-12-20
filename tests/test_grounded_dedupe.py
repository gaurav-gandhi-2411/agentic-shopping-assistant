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


# ---- verifier round 1 (PR #170) ----

RIVALS = [
    _item("A", "White Sherwani | Azania", 47284.0),
    _item("B", "Off-White Sherwani | Azania", 62036.0),
]


@pytest.mark.parametrize(
    "raw",
    [
        "Take the off-white sherwani [item:A] at [price:A] and the white sherwani [item:B] "
        "at [price:B].",
        "Take the off-white sherwani [item:A] at [price:A].",
    ],
)
def test_typed_name_of_a_rival_item_never_lands_beside_the_wrong_price(raw: str) -> None:
    result = ground_reply(raw, RIVALS)
    assert "name_mismatch:A" in result.flags
    assert "off-White" not in result.text  # no glued fragment of the rival's name


def test_exact_typed_copy_of_the_tied_item_still_renders() -> None:
    out = ground_reply("Take the white sherwani [item:A] at [price:A].", RIVALS)
    assert out.text == "Take the White Sherwani at ₹47,284."


def test_equal_price_collapse_only_for_exactly_two_prices() -> None:
    items = [_item("A", "Red Kurta", 700.0), _item("B", "Blue Kurta", 500.0)]
    items.append(_item("C", "Green Kurta", 500.0))
    raw = "Take [item:A], [item:B] and [item:C] at [price:A], [price:B] and [price:C] respectively."
    out = ground_reply(raw, items).text
    assert "₹700, ₹500 and ₹500 respectively" in out
    assert "each" not in out


def test_repeat_price_only_requires_the_most_recently_named_item() -> None:
    raw = "[item:A] at [price:A] and [item:B] at [price:B], also [item:A] at [price:A]."
    out = ground_reply(raw, KURTA).text
    assert out == (
        "Aquamarine Blue Self Textured Cotton Blend Kurta at ₹787 and Men Blue Floral Kurta "
        "at ₹1,249, also Aquamarine Blue Self Textured Cotton Blend Kurta at ₹787."
    )


def test_typed_phrase_check_rejects_when_a_rival_matches_as_well() -> None:
    from src.agents.grounded_names import typed_phrase_names_item

    a, b = RIVALS
    # "off white sherwani" fits B (3 words) better than A (2): A must not count as named
    assert typed_phrase_names_item("the off-white sherwani ", a, [b]) is False
    assert typed_phrase_names_item("the off-white sherwani ", b, [a]) is True


def test_typed_phrase_check_skips_items_sharing_a_short_name() -> None:
    from src.agents.grounded_names import typed_phrase_names_item

    one = _item("A", "Cotton Kurta Set | Store One", 900.0)
    two = _item("B", "Cotton Kurta Set | Store Two", 950.0)
    # without the twin guard "cotton kurta set" would count as naming A (and B) and drop the name
    assert typed_phrase_names_item("the cotton kurta set ", one, [two]) is False
    out = ground_reply("Take the cotton kurta set [item:A].", [one, two]).text
    assert "Store One" in out


# ---- verifier round 2 (PR #170): dashes inside a word, fragments of a longer rival name ----

DASH_ITEMS = [
    _item("A", "White Sherwani | Azania", 47284.0),
    _item("B", "Off-White Sherwani | Azania", 62036.0),
]


@pytest.mark.parametrize("dash", ["-", "‐", "‑", "–", "—"])
@pytest.mark.parametrize("two_items", [False, True])
def test_dash_inside_a_typed_word_is_not_a_clause_break(dash: str, two_items: bool) -> None:
    raw = f"Take the off{dash}white sherwani [item:A] at [price:A]."
    if two_items:
        raw += " Or the white sherwani [item:B] at [price:B]."
    result = ground_reply(raw, DASH_ITEMS)
    assert "off" not in result.text.lower().replace("off-white", "")  # no glued fragment
    assert "name_mismatch:A" in result.flags


def test_spaced_dash_is_still_a_clause_break() -> None:
    raw = "The cheapest is the [item:A] at [price:A] – just [item:A] at [price:A]."
    out = ground_reply(raw, KURTA).text
    assert out.endswith("– just ₹787.")
    assert out.count("Aquamarine") == 1


def test_fragment_of_a_longer_rival_name_fails_closed() -> None:
    items = [
        _item("A", "White Sherwani | Azania", 47284.0),
        _item("B", "Off-White Embroidered Sherwani | Azania", 62036.0),
    ]
    result = ground_reply("Take the off-white sherwani [item:A] at [price:A].", items)
    assert "name_mismatch:A" in result.flags
    items = [
        _item("A", "Sherwani | Azania", 100.0),
        _item("B", "Embroidered Sherwani | TULA", 200.0),
    ]
    result = ground_reply("Take the embroidered sherwani [item:A] at [price:A].", items)
    assert "name_mismatch:A" in result.flags


def test_equal_fit_for_a_rival_does_not_fail_closed() -> None:
    # typed words fit A and B equally well (3 words each): not a mismatch, A's own name renders
    items = [
        _item("A", "Off White Sherwani Set | Azania", 100.0),
        _item("B", "Off-White Sherwani | TULA", 200.0),
    ]
    result = ground_reply("Take the off-white sherwani [item:A] at [price:A].", items)
    assert result.flags == []
    assert result.text == "Take the Off White Sherwani Set at ₹100."


# ---- live check 2026-12-17: full typed name, then a dash / article, then the token ----

KURTA_NAME = "Aquamarine Blue Self Textured Cotton Blend Kurta"


def test_live_shape_typed_name_dash_article_token_prints_name_once() -> None:
    raw = (
        f"The cheapest option is the {KURTA_NAME} – the [item:A] at [price:A] offers a relaxed "
        "fit. Pick one and I can build a look."
    )
    result = ground_reply(raw, KURTA)
    assert result.text == (
        f"The cheapest option is the {KURTA_NAME} at ₹787 offers a relaxed fit. "
        "Pick one and I can build a look."
    )
    assert result.text.count("Aquamarine") == 1


@pytest.mark.parametrize(
    "connector",
    [" – the ", " — the ", " - the ", ": the ", ", the ", " – ", ": ", ", ", " – a ", " – this "],
)
def test_typed_name_connector_token_prints_name_once(connector: str) -> None:
    raw = f"Go for the {KURTA_NAME}{connector}[item:A] at [price:A] today."
    out = ground_reply(raw, KURTA).text
    assert out == f"Go for the {KURTA_NAME} at ₹787 today."


def test_typed_name_connector_token_without_price_token_keeps_catalogue_price() -> None:
    raw = f"Go for the {KURTA_NAME} – the [item:A] today."
    out = ground_reply(raw, KURTA).text
    assert out.count("Aquamarine") == 1
    assert "₹787" in out


def test_different_item_after_the_dash_keeps_both_names() -> None:
    raw = f"Compare the {KURTA_NAME} – the [item:B] at [price:B] is pricier."
    out = ground_reply(raw, KURTA).text
    assert KURTA_NAME in out
    assert "Men Blue Floral Kurta" in out


def test_partial_typed_name_matching_a_rival_keeps_the_token_name() -> None:
    items = [
        _item("A", "Kurta | Azania", 100.0),
        _item("B", "Embroidered Kurta | TULA", 200.0),
    ]
    out = ground_reply("Take the Embroidered Kurta – the [item:A] at [price:A].", items).text
    assert out.count("Kurta") == 2  # typed rival name stays; A is not silently merged into it


def test_name_in_a_previous_sentence_is_not_a_double() -> None:
    raw = f"I like the {KURTA_NAME}. The [item:A] at [price:A] is cheap."
    out = ground_reply(raw, KURTA).text
    assert out.count(KURTA_NAME) == 2


# ---- the repo checker already treats a disclaimer as no claim (user_text set) ----


def test_checker_disclaimer_is_not_a_claim_but_a_delivery_promise_is() -> None:
    from src.agents.claim_checker import check

    saree = [_item("1", "Pink Embellished Satin Saree", 5399.0)]
    user = "Will this be delivered by Friday and is it in stock in size M?"
    ok = (
        "I don’t have delivery or stock details for the Pink Embellished Satin Saree "
        "(₹5,399) in size M, so check the product page for shipping times."
    )
    assert check(ok, saree, user_text=user) == []
    kinds = {v.kind for v in check("It delivers in 2 days.", saree, user_text=user)}
    assert "delivery" in kinds
    stock = {v.kind for v in check("The saree is in stock in size M.", saree, user_text=user)}
    assert "stock" in stock
