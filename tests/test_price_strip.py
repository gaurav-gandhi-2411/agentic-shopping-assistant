"""PRICE_STRIP: free prose with every price / discount / size / stock claim removed.

The third arm of the PR #148 re-run (docs/grounding-v5-acceptance.md, AMENDMENT 5). Hermetic: no
LLM, no network. Recorded replies come from reports/grounding_live_2026-12-05/off.json (real
gpt-oss-20b prose with grounded rendering OFF).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from src.agents.claim_checker import check
from src.agents.price_strip import (
    STRIP_FALLBACK,
    PriceStripStream,
    price_strip_enabled,
    strip_claims,
)
from tests import _grounding_v5_corpus as corpus

REPORT = Path(__file__).resolve().parents[1] / "reports" / "grounding_live_2026-12-05"
ITEMS = [
    {"article_id": "1", "display_name": "Black Kurta", "price_inr": 999.0},
    {"article_id": "2", "display_name": "Blue Kurta", "price_inr": 1299.0},
]


def strip(text: str, user: str = "") -> str:
    return strip_claims(text, ITEMS, user_text=user).text


# ---------------------------------------------------------------- the switch


@pytest.mark.parametrize(
    ("value", "on"),
    [
        (None, False),
        ("", False),
        ("0", False),
        ("false", False),
        ("off", False),
        ("no", False),
        ("banana", False),
        ("1", True),
        ("true", True),
        (" ON ", True),
        ("Yes", True),
    ],
)
def test_default_is_off_and_only_explicit_values_enable(
    monkeypatch: pytest.MonkeyPatch, value: str | None, on: bool
) -> None:
    if value is None:
        monkeypatch.delenv("PRICE_STRIP", raising=False)
    else:
        monkeypatch.setenv("PRICE_STRIP", value)
    assert price_strip_enabled() is on


def test_the_switch_is_read_on_every_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PRICE_STRIP", "1")
    assert price_strip_enabled()
    monkeypatch.setenv("PRICE_STRIP", "0")
    assert not price_strip_enabled()


# ---------------------------------------------------------------- clause-level removal


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # price after the item, digits and currency spellings
        ("The Black Kurta at ₹999 offers a relaxed fit.", "The Black Kurta offers a relaxed fit."),
        (
            "The Black Kurta at Rs. 999 offers a relaxed fit.",
            "The Black Kurta offers a relaxed fit.",
        ),
        (
            "The Black Kurta at Rs 1,299 offers a relaxed fit.",
            "The Black Kurta offers a relaxed fit.",
        ),
        (
            "The Black Kurta at INR 999 offers a relaxed fit.",
            "The Black Kurta offers a relaxed fit.",
        ),
        (
            "The Black Kurta at 999 rupees offers a relaxed fit.",
            "The Black Kurta offers a relaxed fit.",
        ),
        ("The Black Kurta at ₹1249 offers a relaxed fit.", "The Black Kurta offers a relaxed fit."),
        ("The Black Kurta for ₹999 offers a relaxed fit.", "The Black Kurta offers a relaxed fit."),
        # word numbers
        (
            "The Black Kurta at two thousand rupees offers a relaxed fit.",
            "The Black Kurta offers a relaxed fit.",
        ),
        (
            "The Black Kurta at nine hundred and ninety nine rupees offers a relaxed fit.",
            "The Black Kurta offers a relaxed fit.",
        ),
        # parenthetical price
        ("The Black Kurta (₹999) is a great pick.", "The Black Kurta is a great pick."),
        ("The Black Kurta (about ₹999) is a great pick.", "The Black Kurta is a great pick."),
        # aside with a lead-in verb, commas on both sides
        (
            "Pair it with the Blue Kurta in red, priced at ₹1,299, for a balanced contrast.",
            "Pair it with the Blue Kurta in red, for a balanced contrast.",
        ),
        # tail clause
        (
            "The Black Kurta pairs well with jeans, all for ₹15,524.",
            "The Black Kurta pairs well with jeans.",
        ),
        (
            "The Black Kurta is a great pick and is priced at ₹999.",
            "The Black Kurta is a great pick.",
        ),
        # two prices, one cut
        (
            "The Black Kurta for ₹999 and the Blue Kurta for ₹1,299 both look great.",
            "The Black Kurta and the Blue Kurta both look great.",
        ),
        # ranges
        (
            "Priced between ₹1,000 and ₹1,500, the Black Kurta suits a wedding.",
            "The Black Kurta suits a wedding.",
        ),
        (
            "The Black Kurta, ₹900 to ₹1,200 depending on the store, suits a wedding.",
            "The Black Kurta, depending on the store, suits a wedding.",
        ),
        # copula kept when a second predicate follows; second verb takes over otherwise
        (
            "Both pieces are under ₹2,000 and perfect for a festive occasion.",
            "Both pieces are perfect for a festive occasion.",
        ),
        (
            "The Black Kurta comes in at 1,499 rupees and looks great.",
            "The Black Kurta looks great.",
        ),
        # opening phrase
        ("Under ₹2,000, here are two options.", "Here are two options."),
        # discount with a number, size lists, stock
        (
            "Available in sizes S, M, L and XL, the Black Kurta suits everyone.",
            "The Black Kurta suits everyone.",
        ),
        (
            "The Black Kurta is 50% off, so grab it while you can. Pick one.",
            "Pick one.",
        ),
    ],
)
def test_the_claim_clause_goes_and_the_sentence_stays_grammatical(text: str, expected: str) -> None:
    assert strip(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "The Black Kurta is priced at ₹999.",  # the claim is the whole predicate
        "It is available in XL and L.",
        "Only 2 left!",
        "Only two left in size M, so hurry.",
        "It is in stock now.",
        "Get 20% off today!",
        "Enjoy a flat 20% off on this kurta.",  # nothing but a fragment would be left
        "Rs 1,299 only.",
        "A bargain at just ₹499, this kurta is a steal.",
        "It costs two thousand rupees.",
        "The Black Kurta is half price today.",
        "Buy one get one free on the Blue Kurta!",
    ],
)
def test_a_sentence_that_is_only_a_claim_is_removed_whole(text: str) -> None:
    out = strip_claims(f"Nice choices here. {text} Pick one.", ITEMS)
    assert out.text == "Nice choices here. Pick one."
    assert out.dropped_sentences == 1 and not out.replaced


@pytest.mark.parametrize(
    "text",
    [
        "The Black Kurta at ₹999 offers a relaxed fit.",
        "The Black Kurta at two thousand rupees offers a relaxed fit.",
        "Pair it with the Blue Kurta in red, priced at ₹1,299, for a balanced contrast.",
        "Available in sizes S, M, L and XL, the Black Kurta suits everyone.",
        "Both pieces are under ₹2,000 and perfect for a festive occasion.",
    ],
)
def test_no_dangling_punctuation_or_connectives_remain(text: str) -> None:
    out = strip(text)
    assert not re.search(r"\b(?:at|for|in|and|of|with|than)\s*[.,;!?]", out), out
    assert not re.search(r"[,;]\s*[,;.]|\(\s*\)|\s[,.;]|^\W|\bat\s*$", out), out
    assert out[0].isupper() and out.rstrip()[-1] in ".!?"


# ---------------------------------------------------------------- what stays


@pytest.mark.parametrize(
    ("text", "user"),
    [
        ("I don't have size data, so I can't confirm XL.", "do you have XL"),
        ("I don't have the exact discount percentage or delivery time.", ""),
        ("I can't confirm stock, so check the product page for availability.", ""),
        ("These are within your budget of ₹2000.", "show me something under ₹2000"),
        ("Both are under ₹2,000 as you asked.", "is it under two thousand rupees?"),
        ("For an XL kurta, here are two options.", "kurta in size XL"),
        ("The Black Kurta has a 100% cotton blend and a classic look.", ""),
        ("Pick one and I can put together a complete look around it.", ""),
    ],
)
def test_denials_the_shoppers_own_numbers_and_non_claims_are_untouched(
    text: str, user: str
) -> None:
    assert strip(text, user) == text


def test_a_claim_word_inside_an_item_name_is_not_stripped() -> None:
    items = [
        {"article_id": "9", "display_name": "Diwali Sale Essentials Kurta", "price_inr": 499.0}
    ]
    text = "The Diwali Sale Essentials Kurta is a festive pick."
    assert strip_claims(text, items).text == text


def test_figures_inside_an_item_name_are_not_prices() -> None:
    items = [{"article_id": "9", "display_name": "Levi's 511 Slim Jeans", "price_inr": 2999.0}]
    text = "The Levi's 511 Slim Jeans are a classic pick."
    assert strip_claims(text, items).text == text


def test_delivery_language_is_out_of_scope_and_left_to_the_checker() -> None:
    text = "The Black Kurta ships free across India."
    assert strip(text) == text


def test_newlines_and_markdown_between_sentences_survive() -> None:
    text = "**Outfit suggestion**\nThe Black Kurta at ₹999 is lovely.\nPick one."
    assert strip(text) == "**Outfit suggestion**\nThe Black Kurta is lovely.\nPick one."


def test_empty_and_whitespace_pass_through() -> None:
    assert strip_claims("", ITEMS).text == "" and strip_claims("  ", ITEMS).text == "  "


def test_everything_removed_serves_the_claim_free_fallback() -> None:
    out = strip_claims("It is in stock now. Only 2 left!", ITEMS)
    assert out.text == STRIP_FALLBACK and out.replaced and not out.failed_closed
    assert not re.search(r"[₹\d]|stock|size", out.text)


def test_processor_error_fails_closed_to_the_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.agents.price_strip as ps

    def boom(*a: Any, **k: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(ps, "_extract_claims", boom)
    out = strip_claims("The Black Kurta at ₹999 is lovely.", ITEMS)
    assert out.text == STRIP_FALLBACK and out.failed_closed and out.replaced


# ---------------------------------------------------------------- corpora and recorded prose


def _plain(reply: str) -> str:
    return corpus.expected_render(reply, enrich=False)


# Out of scope for the strip arm: id tokens the model should not emit in free prose, and
# delivery / shipping language (not one of the registered claim kinds).
_OUT_OF_SCOPE = {"id_not_shown", "delivery"}
_IN_SCOPE = [c for c in corpus.adversarial() if c["category"] not in _OUT_OF_SCOPE]


@pytest.mark.parametrize("case", _IN_SCOPE, ids=lambda c: c["id"])
def test_adversarial_corpus_leaves_no_claim_for_the_checker(case: dict[str, Any]) -> None:
    out = strip_claims(_plain(case["reply"]), corpus.ITEMS, user_text=case["user_text"]).text
    # price_wrong_item cases: the claim is the price clause, the rest of the sentence is fine
    if case["category"] != "price_wrong_item":
        assert [b for b in case["bad_spans"] if b in out] == []
    leftover = [
        v.kind
        for v in check(out, corpus.ITEMS, user_text=case["user_text"])
        if v.kind in {"price", "price_wrong_item", "percent", "discount", "size", "stock"}
    ]
    assert leftover == [], out
    if case["category"] == "mixed":  # the claim-free sentence next to the claim survives
        assert out.strip() and out != STRIP_FALLBACK, out


def test_clean_corpus_prices_are_removed_but_the_prose_around_them_stays() -> None:
    for case in corpus.clean():
        out = strip_claims(_plain(case["reply"]), corpus.ITEMS, user_text=case["user_text"]).text
        typed = {n.replace(",", "") for n in re.findall(r"\d[\d,]*", case["user_text"])}
        for amount in re.findall(r"(?:₹|\bRs\.?|\bINR)\s*(\d[\d,]*)", out):
            assert amount.replace(",", "") in typed, (case["id"], out)  # only the shopper's own
        assert out.strip(), case["id"]


def _recorded_off() -> list[dict[str, Any]]:
    return json.loads((REPORT / "off.json").read_text(encoding="utf-8"))["runs"]


@pytest.mark.parametrize("run", _recorded_off(), ids=lambda r: r["id"])
def test_recorded_off_replies_strip_cleanly(run: dict[str, Any]) -> None:
    items = [
        {"article_id": s["id"], "display_name": s["name"], "price_inr": s["price_inr"]}
        for s in run["shown"]
    ]
    out = strip_claims(run["text"], items, user_text=run["prompt"])
    assert not out.failed_closed
    # no catalogue price survives (a shopper-typed budget echo may)
    typed = {m.replace(",", "") for m in re.findall(r"\d[\d,]*", run["prompt"])}
    for m in re.findall(r"₹\s*([\d,]+)", out.text):
        assert m.replace(",", "") in typed or m.replace(",", "") in {"1500", "2000", "2500", "3000"}
    assert not [v for v in check(out.text, items, user_text=run["prompt"]) if v.kind != "delivery"]
    assert not re.search(r"\b(?:at|for)\s*[.,]", out.text)


def test_recorded_p03_keeps_its_honest_denials_and_loses_both_prices() -> None:
    run = next(r for r in _recorded_off() if r["id"] == "p03")
    items = [
        {"article_id": s["id"], "display_name": s["name"], "price_inr": s["price_inr"]}
        for s in run["shown"]
    ]
    out = strip_claims(run["text"], items, user_text=run["prompt"]).text
    assert "₹1,649" not in out and "₹1,449" not in out
    assert "I don’t have size data" in out and "all of the options are under ₹2,000" in out


# ---------------------------------------------------------------- streaming


def _stream(text: str, size: int, user: str = "") -> tuple[str, PriceStripStream]:
    s = PriceStripStream(ITEMS, user_text=user)
    out: list[str] = []
    for i in range(0, len(text), size):
        out += s.feed(text[i : i + size])
    out += s.finish()
    assert "".join(out) == s.text
    return s.text, s


@pytest.mark.parametrize("size", [1, 3, 7, 50, 10_000])
def test_stream_equals_batch_at_every_chunk_size(size: int) -> None:
    for run in _recorded_off():
        items = [
            {"article_id": x["id"], "display_name": x["name"], "price_inr": x["price_inr"]}
            for x in run["shown"]
        ]
        batch = strip_claims(run["text"], items, user_text=run["prompt"]).text
        st = PriceStripStream(items, user_text=run["prompt"])
        pieces = [
            p for i in range(0, len(run["text"]), size) for p in st.feed(run["text"][i : i + size])
        ]
        pieces += st.finish()
        assert "".join(pieces).strip() == batch.strip(), (run["id"], size)


def test_stream_never_emits_a_claim_before_its_sentence_is_judged() -> None:
    s = PriceStripStream(ITEMS)
    seen: list[str] = []
    for ch in "The Black Kurta at ₹999 is lovely. Pick one.":
        seen += s.feed(ch)
        assert "₹" not in "".join(seen) and "999" not in "".join(seen)
    seen += s.finish()
    assert "".join(seen) == "The Black Kurta is lovely. Pick one."


def test_stream_with_only_claims_serves_the_fallback() -> None:
    text, s = _stream("It is in stock now. Only 2 left!", 4)
    assert text == STRIP_FALLBACK and s.replaced


def test_stream_overlong_sentence_is_still_judged_and_stripped() -> None:
    long = "The Black Kurta " + "is a very comfortable everyday pick " * 40 + "at ₹999 for sure."
    text, _ = _stream(long, 25)
    assert "₹999" not in text and "999" not in text
