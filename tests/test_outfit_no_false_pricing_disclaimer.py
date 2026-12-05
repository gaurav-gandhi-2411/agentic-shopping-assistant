"""p07 of the 2026-12-05 live eval: an outfit reply that said "I don't have pricing information"
four times while 12 priced cards were shown (same text in both arms, so not a grounding effect).

Mechanism: generate_rationales -> validate_rationale -> validate_response. A rationale sentence with
a price-ish word the keyword scrub does not allow ("affordable", "cost", "cheaper", ...) was replaced
by the chat-reply disclaimer "I don't have pricing information - check the product page". For a
one-sentence rationale that disclaimer became the whole rationale, the all-dropped template
fallback never fired (the disclaimer is non-empty), and every variant of the look carried it. The
raw LLM rationale JSON was not recorded, so the exact trigger word is unknown; the recorded final
text, four copies of the disclaimer, can only come from this replacement.

Fix: validate_rationale scrubs without a disclaimer (the sentence is dropped, an emptied rationale
falls back to the look's template). Chat replies (validate_response default) are unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.agents.grounding import _FALLBACK_MSGS, validate_rationale, validate_response
from src.agents.outfit.rationale import generate_rationales, template_rationale

REPORT = Path(__file__).resolve().parents[1] / "reports" / "grounding_live_2026-12-05"
DISCLAIMER = "I don't have pricing information"


def _recorded_p07() -> dict[str, Any]:
    data = json.loads((REPORT / "on_sentence_mode.json").read_text(encoding="utf-8"))
    return next(r for r in data["runs"] if r["id"] == "p07")


def _look(variant: str) -> dict[str, Any]:
    """The mustard anarkali look of the recorded p07 (shown cards: anarkali, dupatta, juttis)."""
    return {
        "look_id": f"p07-{variant}",
        "variant_label": variant,
        "occasion": "wedding",
        "gender": "women",
        "seed_item": {
            "article_id": "8619422122134",
            "prod_name": "Mustard Embroidered Chiffon Anarkali Suit Set With Dupatta",
            "colour": "yellow",
            "product_type": "anarkali",
            "price_inr": 2219.0,
        },
        "complements": [
            {
                "article_id": "8832055804126",
                "prod_name": "Mustard allover embriodred phoolkari dupatta",
                "colour": "yellow",
                "product_type": "dupatta",
                "_slot": "accessory",
                "price_inr": 1319.0,
            },
            {
                "article_id": "8995049865495",
                "prod_name": "Dilbaro Juttis",
                "colour": "yellow",
                "product_type": "juttis",
                "_slot": "footwear",
                "price_inr": 1800.0,
            },
        ],
    }


class _PriceyLLM:
    """Returns one rationale per look, each a single sentence with a price-ish word."""

    def generate(self, prompt: str, system: str | None = None, **kw: Any) -> str:
        n = prompt.count('"occasion"')
        return json.dumps(
            ["A mustard anarkali that is wonderfully affordable for the wedding."] * n
        )


def test_the_recorded_p07_text_is_the_disclaimer_repeated_and_nothing_else() -> None:
    text = _recorded_p07()["text"]
    assert text.count(DISCLAIMER) == 4
    assert _recorded_p07()["n_items"] == 12  # while twelve cards with prices were shown


def test_old_behaviour_is_still_what_chat_replies_get() -> None:
    cleaned, flags = validate_response(
        "A wonderfully affordable pick.", [], allow_price_mentions=False
    )
    assert cleaned == _FALLBACK_MSGS["price"] and flags


def test_rationale_scrub_drops_the_sentence_and_signals_all_dropped() -> None:
    look = _look("base")
    items = [look["seed_item"], *look["complements"]]
    cleaned, flags = validate_rationale("A wonderfully affordable pick.", items, "wedding")
    assert DISCLAIMER not in cleaned and "rationale:all_dropped" in flags
    assert any(f.startswith("price:") for f in flags)  # the claim was still caught


def test_rationale_keeps_the_clean_sentences_next_to_a_scrubbed_one() -> None:
    look = _look("base")
    items = [look["seed_item"], *look["complements"]]
    cleaned, _ = validate_rationale(
        "The yellow anarkali anchors the look. It is wonderfully affordable.", items, "wedding"
    )
    assert cleaned == "The yellow anarkali anchors the look."


@pytest.mark.parametrize("budget", [None, 5000.0])
def test_four_variants_get_template_rationales_never_the_disclaimer(budget: float | None) -> None:
    looks = [_look(v) for v in ("base", "Dressier", "Lighter", "Colour story")]
    out = generate_rationales(
        looks,
        _PriceyLLM(),  # type: ignore[arg-type]
        occasion="wedding",
        gender="women",
        budget_inr=budget,
        user_context="Outfit for my cousin's wedding, women, budget 5000",
    )
    assert len(out) == 4
    for look, text in zip(looks, out):
        assert "pricing information" not in text and "product page" not in text
        assert text == template_rationale(look)
        assert "anarkali" in text
