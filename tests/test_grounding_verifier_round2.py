"""Regression tests for the independent verifier's second round on PR #148.

Every input below is a verbatim reproducer from the verifier (size_adv / size2 / deliv / strip /
render files) or a templated generalisation of one. Hermetic, deterministic, offline.
"""

from __future__ import annotations

import itertools
import re
from typing import Any

import pytest

from src.agents.claim_checker import _extract_claims, check
from src.agents.grounded_names import name_parts
from src.agents.grounded_render import ground_reply
from src.agents.price_strip import STRIP_FALLBACK, strip_claims
from tests._grounding_v5_corpus import VERIFIER_DELIVERY_CLAIMS, VERIFIER_SIZE_CLAIMS

VITEMS = [
    {
        "article_id": "100",
        "display_name": "Blue Printed Woolen Kurta (Blue kurta)",
        "price_inr": 1649.0,
    },
    {
        "article_id": "200",
        "display_name": "Women Brown Cotton Kurta (Brown kurta)",
        "price_inr": 1449.0,
    },
]
XL = "Do you have a kurta in XL?"

# ------------------------------------------------------------------ MED 3: size-echo exemption


@pytest.mark.parametrize("sentence", VERIFIER_SIZE_CLAIMS)
def test_an_availability_or_fit_assertion_next_to_the_size_echo_is_still_a_claim(
    sentence: str,
) -> None:
    assert check(sentence, VITEMS, user_text=XL), sentence


@pytest.mark.parametrize(
    "sentence",
    [
        "For an XL kurta, here are two.",
        "Your XL kurta options are below.",
        "For an XL kurta, check out these picks.",
    ],
)
def test_positive_controls_the_plain_echo_is_not_a_claim(sentence: str) -> None:
    assert check(sentence, VITEMS, user_text="a kurta in XL") == []


def test_an_item_name_containing_size_is_not_an_assertion() -> None:
    items = [{"article_id": "5", "display_name": "Plus Size Purple Kurta", "price_inr": 739.0}]
    assert check("For an XL kurta, try the Plus Size Purple Kurta.", items, user_text=XL) == []


# ------------------------------------------------------------------ MED 4: delivery verb


@pytest.mark.parametrize("sentence", VERIFIER_DELIVERY_CLAIMS)
def test_shipping_language_is_a_claim(sentence: str) -> None:
    assert [v.kind for v in check(sentence, VITEMS, user_text="kurta")], sentence


@pytest.mark.parametrize(
    "sentence",
    [
        "The blue kurta delivers a sleek cut.",
        "It delivers real polish.",
        "The Blue Kurta delivers a sleek cotton‑blend cut that is comfortable.",
        "It delivers drama and elegance.",
    ],
)
def test_figurative_delivers_plus_a_quality_noun_is_not_a_claim(sentence: str) -> None:
    assert check(sentence, VITEMS, user_text="kurta") == [], sentence


# ------------------------------------------------------------------ HIGH 1 / 2: PRICE_STRIP

VERIFIER_STRIP = [
    "The Blue Kurta is priced at ₹1,649 and looks great.",
    "The Blue Kurta costs Rs. 1,299/- today.",
    "Get it for INR 999 only.",
    "It is two thousand rupees.",
    "It costs fifteen hundred.",
    "At 1.2k it is a steal.",
    "It is ₹ 1 299 right now.",
    "Prices range ₹500–₹900 across the picks.",
    "Enjoy 20% off this week.",
    "Flat 20 percent discount on the Blue Kurta.",
    "It is half price right now.",
    "Only 2 left in stock.",
    "The Blue Kurta is in stock and ready.",
    "Available in XL and L.",
    "Priced at ₹1,649, the Blue Kurta is a classic.",
    "The Blue Kurta (₹1,649) is a classic.",
    "₹1,649 is what the Blue Kurta costs.",
    "Grab the Blue Kurta for ₹1,649.",
    "The Blue Kurta is ₹1,649 and the Brown Kurta is ₹1,449.",
    "The Blue Kurta at ₹1,649 is lovely, while the Brown one is cheaper at ₹1,449 and warm.",
    "₹1,649.",
    "Rs 1649 only!",
    "Under 2k you get two great picks.",
    "It comes in sizes S, M, L and XL.",
    "Size M is available, and size L is sold out.",
    "Save ₹300 on this kurta and it looks great.",
    "A 30% discount makes it a bargain.",
    "Buy one get one free on all kurtas.",
    "Just a thousand rupees.",
    "One thousand six hundred and forty nine rupees.",
    "Only a few pieces left.",
    "Sold out in S.",
    "Both are under 2000 and in stock.",
    "Around ₹1,500 to ₹1,700, and both are good.",
    "Rs.1,299/- or INR 999, whichever you prefer, and both look great.",
    "Costs about 1,5oo bucks.",
    "The price is ₹1,649, which is a good deal.",
    "It's priced at 1649 rupees, great.",
    "It's just 1649/-.",
    "Rupees 1649 for this one.",
    "USD 20 is the price.",
    "For ₹1,649, you get a fine kurta, and it ships soon.",
    "Discounted by 15 per cent, it is a good pick.",
    "Sizes: S/M/L/XL are all in stock.",
    "The Blue Kurta is ₹ 1 299 and great.",
    "It retails for $20 or so.",
    "It costs twelve ninety nine.",
    "It costs one thousand and fifty rupees and fits well.",
    "Rupees one thousand only, and it is lovely.",
    "A grand gets you a kurta.",
    "It costs 1 lakh.",
    "Ten percent off today, and the fit is good.",
    "Buy 2 get 1, and enjoy.",
    "Two for one on this kurta.",
    "Available in size 38 and size 40.",
    "The Blue Kurta is priced at ₹1,649 and the Brown at ₹1,449.",
    "The Blue is ₹1,649, the Brown is ₹1,449, and both are good.",
    "Between ₹1,000 and ₹2,000 you will find these.",
    "The Blue Kurta costs just 1649 rupees but is worth it.",
    "Fifteen hundred rupees for this kurta.",
    "It costs eighteen hundred, which is fair.",
    "It costs nineteen ninety nine, which is fair.",
    "Half off the Blue Kurta, great.",
    "Two hundred rupees off the Blue Kurta, great.",
    "It's 20 per cent cheaper than the other.",
    "Both are under ₹2,000, perfect for you.",
    "It comes in S, M and L, and the fabric is soft.",
    "Only two pieces left, hurry, and the fabric is soft.",
    "Last piece available!",
    "Priced between ₹1,449 and ₹1,649, both kurtas look great.",
    "Rs. 1,299/-.",
    "Costs Rs. 1,299/- and ships fast.",
    "Selling at 1,649 INR, the Blue Kurta is bold.",
    "Eligible for a 10% discount.",
    "The 30 percent cheaper option is good.",
    "Both fit in XL, and look good.",
    "Stocked in all sizes.",
    "Few left.",
    "limited stock, grab it.",
    "Fifteen hundred and ninety nine rupees only.",
    "nineteen hundred rupees.",
    "Under two thousand rupees, you get a good kurta.",
    "Costing around 2 thousand, it is good.",
    "₹1,649/-",
    "₹1.6k, nice and warm.",
    "It costs fifteen hundred.",
    "It costs eighteen hundred, which is fair.",
    "Costing around 2 thousand, it is good.",
]

_PRICE_FIGURE = re.compile(
    r"(?:₹|\bRs\.?|\bINR\b|\bUSD\b|\$)\s*\d|\d[\d,]*\s*(?:rupees?|/-|bucks|k\b|lakh|thousand)",
    re.I,
)
_NUMBER_WORD = re.compile(
    r"\b(?:een|teen|ety|ty|hundred|thousand|lakhs?|lacs?|crores?|grand|fifteen|eighteen|nineteen|"
    r"twelve|fifty|ninety|forty)\b",
    re.I,
)
_BAD_START = re.compile(
    r"^(?:is|are|was|were|off|selling|priced|at|for|and|or|but|which|whichever)\b", re.I
)
_STRIP_KINDS = {"price", "percent", "discount", "size", "stock"}


def _assert_clean_strip(sentence: str, user: str = "show me a kurta") -> str:
    out = strip_claims(sentence, VITEMS, user_text=user).text
    if out == STRIP_FALLBACK:
        return out
    assert not _PRICE_FIGURE.search(out), (sentence, out)
    assert not _NUMBER_WORD.search(out), (sentence, out)
    left = [c.kind for c in _extract_claims(out) if c.kind in _STRIP_KINDS]
    assert not left, (sentence, out, left)
    assert not _BAD_START.match(out), (sentence, out)
    assert not re.search(
        r"\bis the\b|\bat\s*[.,]|[,;]\s*[,;]|\band\s*[.,]|\bfor\s*[.,]|\(\s*\)", out
    ), (
        sentence,
        out,
    )
    assert out[0].isupper() or not out[0].isalpha(), (sentence, out)
    return out


@pytest.mark.parametrize("sentence", VERIFIER_STRIP)
def test_every_verifier_strip_input_leaves_no_claim_residue_and_no_broken_grammar(
    sentence: str,
) -> None:
    _assert_clean_strip(sentence)


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        ("It costs fifteen hundred.", STRIP_FALLBACK),
        ("It costs eighteen hundred, which is fair.", STRIP_FALLBACK),
        ("It costs nineteen ninety nine, which is fair.", STRIP_FALLBACK),
        ("Costing around 2 thousand, it is good.", "It is good."),
        ("Rupees one thousand only, and it is lovely.", STRIP_FALLBACK),
        ("Last piece available!", STRIP_FALLBACK),
        ("The Blue Kurta is ₹1,649 and the Brown Kurta is ₹1,449.", STRIP_FALLBACK),
        ("The Blue Kurta is priced at ₹1,649 and the Brown at ₹1,449.", STRIP_FALLBACK),
        ("₹1,649 is what the Blue Kurta costs.", STRIP_FALLBACK),
        ("Two hundred rupees off the Blue Kurta, great.", STRIP_FALLBACK),
        ("USD 20 is the price.", STRIP_FALLBACK),
        ("Selling at 1,649 INR, the Blue Kurta is bold.", "The Blue Kurta is bold."),
        ("A grand gets you a kurta.", STRIP_FALLBACK),
    ],
)
def test_the_verifiers_exact_failures_now_give_a_clean_result(sentence: str, expected: str) -> None:
    assert strip_claims(sentence, VITEMS, user_text="show me a kurta").text == expected


def test_with_other_sentences_around_only_the_bad_one_goes() -> None:
    text = "Nice picks. It costs fifteen hundred. Pick one."
    assert strip_claims(text, VITEMS).text == "Nice picks. Pick one."


def test_the_shoppers_own_word_number_budget_still_survives() -> None:
    out = strip_claims(
        "Both are under two thousand rupees and lovely.",
        VITEMS,
        user_text="is it under two thousand rupees?",
    ).text
    assert out == "Both are under two thousand rupees and lovely."


_AMOUNTS = [
    "₹1,649",
    "Rs. 1,299/-",
    "Rs 1,299",
    "INR 999",
    "1649 rupees",
    "fifteen hundred",
    "eighteen hundred rupees",
    "nineteen ninety nine",
    "two thousand",
    "2 thousand",
    "1 lakh",
    "one thousand and fifty rupees",
    "a thousand rupees",
    "twelve ninety nine",
    "Rupees 999",
    "$20",
    "USD 20",
    "1.2k",
    "₹1.6k",
    "fifteen hundred and ninety nine rupees",
]
_PRICE_TEMPLATES = [
    "It costs {a}.",
    "The Blue Kurta is priced at {a} and looks great.",
    "Get it for {a} only.",
    "Grab the Blue Kurta for {a}, it is lovely.",
    "Costing around {a}, it is good.",
    "Selling at {a}, the Blue Kurta is bold.",
    "{a} is what the Blue Kurta costs.",
    "The Blue Kurta is {a} and the Brown Kurta is {b}.",
    "The Blue Kurta (about {a}) is a classic.",
    "Pair it with the Brown Kurta, priced at {a}, for contrast.",
]
_STOCK_TEMPLATES = [
    "{s}.",
    "The Blue Kurta is great. {s}.",
    "{s}, and the fabric is soft.",
    "Pick one, because {s}.",
]
_STOCK_PHRASES = [
    "Only 2 left",
    "Only two pieces left",
    "Last piece available",
    "In stock now",
    "Available in XL and L",
    "Sold out in S",
    "Few left",
    "Limited stock",
    "It comes in sizes S, M and L",
    "Stocked in all sizes",
    "Only a few pieces left",
    "Sizes: S/M/L/XL are all in stock",
]


def _generated() -> list[str]:
    out = [
        t.format(a=a, b=b)
        for t, (a, b) in itertools.product(_PRICE_TEMPLATES, zip(_AMOUNTS, reversed(_AMOUNTS)))
    ]
    out += [t.format(s=s) for t, s in itertools.product(_STOCK_TEMPLATES, _STOCK_PHRASES)]
    return out


def test_generated_property_no_residue_in_at_least_200_templated_inputs() -> None:
    cases = _generated()
    assert len(cases) >= 200
    for sentence in cases:
        _assert_clean_strip(sentence)


# ------------------------------------------------------------------ MED 5: names / render

RITEMS = [
    {"article_id": "1", "display_name": "Dress (Wine)", "price_inr": 999.0},
    {"article_id": "2", "display_name": "Pack of 3 | Cotton Socks | Zudio", "price_inr": 299.0},
    {
        "article_id": "4",
        "display_name": "Extra Long Embroidered Anarkali Floor Length Festive Wedding Occasion Silk Kurta Set With Dupatta And Palazzo Pants For Women",
        "price_inr": 4999.0,
    },
    {
        "article_id": "5",
        "display_name": "Women Brown Cotton Kurta (Brown kurta)",
        "price_inr": 1449.0,
    },
    {
        "article_id": "6",
        "display_name": "Women Brown Cotton Kurta (Brown kurta)",
        "price_inr": 1899.0,
    },
    {"article_id": "9", "display_name": "Kurta", "price_inr": 500.0},
    {"article_id": "12", "display_name": "Blue Silk Saree", "price_inr": 3000.0},
    {"article_id": "13", "display_name": "Navy Linen Shirt (Navy shirt)", "price_inr": 1999.0},
]


def _render(text: str, items: list[dict[str, Any]] | None = None) -> Any:
    return ground_reply(text, items or RITEMS, user_text="show me kurtas")


def test_a_generic_head_is_joined_with_the_next_segment() -> None:
    assert name_parts(RITEMS[1])[0] == "Pack of 3 Cotton Socks"
    only = {"display_name": "Pack of 3 | Zudio", "product_type": "socks"}
    assert name_parts(only)[0] == "Pack of 3 socks"


def test_the_cap_keeps_the_product_type() -> None:
    short = name_parts(RITEMS[2])[0]
    assert short == "Extra Long Embroidered Anarkali" and len(short) <= 60
    typeless = {
        "display_name": "Extra Long Embroidered Floor Length Festive Wedding Occasion Special Edition",
        "product_type": "kurta set",
    }
    out = name_parts(typeless)[0]
    assert len(out) <= 60 and out.endswith("kurta set")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The plain Wine Dress [item:1] is nice.", "The plain Dress (₹999) is nice."),
        ("The Dress (Wine) [item:1] looks good.", "The Dress (₹999) looks good."),
        ("Try [item:9] and the Kurta [item:9].", "Try Kurta (₹500) and the Kurta."),
        ("Try the Kurta [item:9] kurta.", "Try the Kurta (₹500)."),
        ("Try Pack of 3 Cotton Socks [item:2] now.", "Try Pack of 3 Cotton Socks (₹299) now."),
        ("Try [item:5] (₹1,449) now.", "Try Women Brown Cotton Kurta (₹1,449) now."),
        ("Try [item:5] for ₹1,449.", "Try Women Brown Cotton Kurta for ₹1,449."),
        ("The Brown Kurta [item:6] is a pick.", "The Women Brown Cotton Kurta (₹1,899) is a pick."),
        ("Try [item:5].", "Try Women Brown Cotton Kurta (₹1,449)."),
        ("Try [item:9] and [item:6].", "Try Kurta (₹500) and Women Brown Cotton Kurta (₹1,899)."),
        (
            "Try [item:1], [item:5] and [item:9].",
            "Try Dress (₹999), Women Brown Cotton Kurta (₹1,449) and Kurta (₹500).",
        ),
    ],
)
def test_render_never_doubles_a_word_or_a_price(text: str, expected: str) -> None:
    out = _render(text)
    assert out.text == expected and not out.replaced, (out.text, out.flags)


def test_another_items_typed_name_before_a_token_fails_closed() -> None:
    out = _render("Try Blue Silk Saree [item:5]. Also Dress [item:1] is nice.")
    assert "name_mismatch:5" in out.flags
    assert out.text == "Also Dress (₹999) is nice."  # only the mixed-up sentence goes


def test_the_checker_maps_a_rendered_short_name_to_its_item() -> None:
    ok = check("Try Dress (₹999) and Navy Linen Shirt (₹1,999).", RITEMS)
    assert ok == []
    wrong = check("Try Dress (₹1,999) and Navy Linen Shirt (₹999).", RITEMS)
    assert [v.kind for v in wrong] == ["price_wrong_item", "price_wrong_item"]


def test_a_price_on_the_wrong_item_stays_a_hard_failure() -> None:
    out = _render("Try [item:1] at [price:9].")
    assert out.replaced and "price_wrong_item:9" in out.flags  # bound by id, not by name text
    out2 = _render("Try [item:9] at [price:5].")
    assert out2.replaced


def test_a_one_word_item_name_does_not_take_over_a_longer_names_price() -> None:
    out = _render("Try [item:5] at [price:5] and [item:9] at [price:9].")
    assert not out.replaced, out.flags
