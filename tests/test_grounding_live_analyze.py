"""scripts/grounding_live_analyze.py: compliance and untraced-number logic. Offline."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "grounding_live_analyze",
    Path(__file__).resolve().parents[1] / "scripts" / "grounding_live_analyze.py",
)
assert _SPEC and _SPEC.loader
an = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(an)

IDS = {"101", "202"}


def test_compliant_reply() -> None:
    c = an.raw_compliance("Try [item:101] at [price:101], or [item:202].", IDS)
    assert c["compliant"] and c["good"] == 3


def test_invalid_id_malformed_token_and_bare_price_are_not_compliant() -> None:
    assert not an.raw_compliance("[item:999] is nice", IDS)["compliant"]
    assert an.raw_compliance("[item:999] is nice", IDS)["invalid_id"] == 1
    assert an.raw_compliance("[item: 10 1] x [item:101]", IDS)["malformed"] == 1
    assert not an.raw_compliance("[item:101] costs Rs 1,499", IDS)["compliant"]
    assert not an.raw_compliance("No tokens at all.", IDS)["compliant"]


def _run(text: str, prompt: str = "show kurta") -> dict[str, object]:
    return {
        "text": text,
        "prompt": prompt,
        "shown": [{"id": "0123456", "name": "Cotton Kurta", "price_inr": 1499.0}],
    }


def test_untraced_numbers_flag_digits_and_word_numbers() -> None:
    assert an.untraced_numbers(_run("Cotton Kurta is Rs 1,499.")) == []
    assert an.untraced_numbers(_run("It is only Rs 1,299 today"))[0]["number"] == "1,299"
    words = an.untraced_numbers(_run("It costs two thousand rupees"))
    assert [w["number"].strip() for w in words] == ["2000"]


def test_pronoun_one_and_name_word_one_are_not_claims() -> None:
    assert an.untraced_numbers(_run("Pick one and I can help")) == []
    assert an.untraced_numbers(_run("The Lavender One-Piece Dress is nice")) == []


def test_bare_price_echoing_the_shopper_budget_stays_compliant() -> None:
    c = an.raw_compliance(
        "[item:101] fits your ₹1,500 budget", IDS, "I have fifteen hundred rupees"
    )
    assert c["compliant"] and c["bare_prices"] == []
    c2 = an.raw_compliance("[item:101] is ₹1,299", IDS, "I have fifteen hundred rupees")
    assert not c2["compliant"]


def test_shopper_number_echo_is_traced() -> None:
    assert an.untraced_numbers(_run("Under 1500 you have this", "office wear under 1500")) == []
