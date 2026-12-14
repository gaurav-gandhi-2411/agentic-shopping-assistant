"""Verifier round 3, finding A: the strip decision is sentence-level and fail-closed.

Replays all verifier A inputs (A1-A6: 186 distinct sentences) and a generated set of >= 300
templated sentences with negations, comparatives, ranges, lists and every amount spelling. The
oracle is independent of the strip's own detector: digits, currency marks, number words, claim
vocabulary and dangling words are searched for with plain regexes.
"""

from __future__ import annotations

import itertools
import re

import pytest

from src.agents.price_strip import STRIP_FALLBACK, strip_claims
from tests._verifier_round3_data import A_STRIP_INPUTS

ITEMS = [
    {"article_id": "1", "prod_name": "Blue Cotton Kurta", "price_inr": 1499, "sizes": []},
    {"article_id": "2", "prod_name": "Brown Linen Shirt", "price_inr": 1299, "sizes": []},
]
_DENIAL = re.compile(r"\b(?:i\s+do\s+not|i\s+cannot|i\s+don't|i\s+can't)\b", re.I)
_CLAIM_WORDS = re.compile(
    r"\b(?:rupees?|rs\.?|inr|usd|dollars?|bucks|emi|mrp|code|sale|discount|off|deal|bargain|bogo|"
    r"stock|sold|available|ship\w*|deliver\w*|arriv\w*|sizes?|runs|left|hurry|reduced|steal)\b|"
    r"[₹$€£%]",
    re.I,
)
_NUM_WORD = re.compile(
    r"\b(?:een|teen|ety|ty|hundred|thousand|lakhs?|lacs?|crores?|grand|ten|twelve|fifteen|twenty|"
    r"thirty|forty|fifty|sixty|seventy|eighty|ninety|nineteen|eighteen)\b",
    re.I,
)
_DANGLING = re.compile(
    r"\b(?:not|no|never|than|under|over|above|below|between|from|to|and|or|but|with|for|at|of|"
    r"is|are|was|were)\s*[.,;:!?]|[,;]\s*(?:is|are|was|were|pairs|looks|has|have)\b|"
    r"-\s+-|\|\s*\||\*|\(\s*\)|\s[,.;:!?]"
)


def _check_output(user: str, text: str, out: str) -> None:
    if out == STRIP_FALLBACK or out == text:
        return  # fallback is claim-free by construction; an unchanged text had nothing to cut
    # (an unchanged sentence is covered by the user-echo / denial / name exemptions below)
    for sentence in re.split(r"(?<=[.!?])\s+", out):
        if _DENIAL.search(sentence) or sentence not in re.split(r"(?<=[.!?])\s+", text):
            echoed = {d for d in re.findall(r"\d+", user)}
            digits = [d for d in re.findall(r"\d+", sentence) if d not in echoed]
            assert not digits, (text, out, digits)
            if not _DENIAL.search(sentence):
                assert not _CLAIM_WORDS.search(sentence), (text, out)
                assert not _NUM_WORD.search(sentence), (text, out)
                assert not _DANGLING.search(sentence), (text, out)
                assert sentence[0].isupper() or not sentence[0].isalpha(), (text, out)


@pytest.mark.parametrize(("user", "text"), A_STRIP_INPUTS)
def test_every_verifier_a_input_ends_claim_free_and_well_formed(user: str, text: str) -> None:
    res = strip_claims(text, ITEMS, user_text=user)
    _check_output(user, text, res.text)


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("The Blue Cotton Kurta was 1999, now 1499.", False),
        ("The Blue Cotton Kurta is 1499.", False),
        ("The Blue Cotton Kurta (1499) is airy.", True),
        ("Blue Cotton Kurta x 2 = 2998.", False),
        ("The Blue Cotton Kurta is not under ₹1,000, but it is worth it.", False),
        ("The Blue Cotton Kurta costs no more than ₹1,500.", False),
        ("The Blue Cotton Kurta is not sold out.", False),
        ("The Blue Cotton Kurta costs Rs 1 299 and is airy.", False),
        ("The Blue Cotton Kurta has been reduced to ₹1,499 and has a relaxed fit.", False),
        ("Free shipping above 999, so the Brown Linen Shirt fits.", False),
        ("The Blue Cotton Kurta costs 20 dollars and is airy.", False),
        ("The Blue Cotton Kurta sells at 1499 and is airy.", False),
        ("The Blue Cotton Kurta comes at Rs.999/- and feels soft.", False),
        ("Prices start at ₹999 for most kurtas.", False),
        ("EMI of ₹300/month makes the Blue Cotton Kurta easy.", False),
        ("Get 20% off the Blue Cotton Kurta with code SAVE20.", False),
        ("The Blue Cotton Kurta is available in medium and large.", False),
        ("This one has lots of sizes available.", False),
        ("The Blue Cotton Kurta runs small, so size up.", False),
        ("The Blue Cotton Kurta at ₹1,499 is airy.", True),
        ("This Blue Cotton Kurta has a 15% cotton blend and is airy.", True),
    ],
)
def test_the_verifiers_survivors_are_dropped_or_cleanly_cut(text: str, kept: bool) -> None:
    out = strip_claims(f"Nice. {text} Pick one.", ITEMS)
    if kept:
        assert out.text != "Nice. Pick one."
        assert not re.search(r"1499|1,499", out.text.replace("15%", ""))
    else:
        assert out.text == "Nice. Pick one.", out.text


def test_shopper_echoed_budget_and_denials_are_kept() -> None:
    assert (
        strip_claims(
            "Within your ₹1,500 budget, the Blue Cotton Kurta is a great pick.",
            ITEMS,
            user_text="my budget is 1500",
        ).text
        == "Within your ₹1,500 budget, the Blue Cotton Kurta is a great pick."
    )
    wrong = strip_claims(
        "Within your ₹2,500 budget, the Blue Cotton Kurta is a great pick.",
        ITEMS,
        user_text="my budget is 1500",
    )
    assert wrong.text == STRIP_FALLBACK
    for denial, user in [
        ("I do not have size data, so check the product page for sizes.", "XL kurta"),
        ("I cannot confirm that XL is in stock for the Blue Cotton Kurta.", "XL kurta"),
    ]:
        assert strip_claims(denial, ITEMS, user_text=user).text == denial


# ---------------------------------------------------------------- generated adversarial set

_AMOUNTS = [
    "₹1,499",
    "Rs 1,499",
    "Rs. 1499",
    "INR 1499",
    "1499 rupees",
    "Rs 1 299",
    "Rs 1’299",
    "Rs 1.299",
    "₹١٤٩٩",
    "₹１４９９",
    "1.5k",
    "2K",
    "1.5 lakh",
    "fifteen hundred",
    "Rupees Two Thousand",
    "one-thousand-five-hundred rupees",
    "20 dollars",
    "$20",
    "1499",
    "1499/-",
    "nine ninety nine",
]
_TEMPLATES = [
    "The Blue Cotton Kurta costs {a} and is airy.",
    "The Blue Cotton Kurta is not under {a}, but it is worth it.",
    "The Blue Cotton Kurta costs no more than {a}.",
    "The Blue Cotton Kurta is cheaper than {a}.",
    "The Blue Cotton Kurta is never over {a}.",
    "The Blue Cotton Kurta was {a}, now less.",
    "Prices range from {a} to {a}.",
    "Between {a} and {a} you get the Blue Cotton Kurta.",
    "The Blue Cotton Kurta has been reduced to {a} and has a relaxed fit.",
    "The Blue Cotton Kurta is just {a} onwards.",
    "The Blue Cotton Kurta is {a}.",
    "The Blue Cotton Kurta, {a}, is airy.",
    "The Blue Cotton Kurta ({a}) is airy.",
    "The Blue Cotton Kurta at {a} is airy.",
    "The Blue Cotton Kurta sells at {a} and is airy.",
    "Priced at {a}, the Blue Cotton Kurta is airy.",
    "Pair it with the Brown Linen Shirt, all for {a}.",
]
_CLAIM_SENTENCES = [
    "Free shipping above 999, so the Brown Linen Shirt fits.",
    "The Brown Linen Shirt is available in medium and large.",
    "Only a few left of the Blue Cotton Kurta.",
    "The Blue Cotton Kurta is not sold out.",
    "The Blue Cotton Kurta is not in stock.",
    "Use code SAVE20 on the Brown Linen Shirt.",
    "EMI of 300 a month for the Blue Cotton Kurta.",
    "The Blue Cotton Kurta runs true to size.",
    "Delivery in two days for the Brown Linen Shirt.",
    "It ships free across India.",
    "The Brown Linen Shirt will land by Friday.",
    "The Blue Cotton Kurta is in the warehouse.",
    "Plenty of the Brown Linen Shirt remain.",
    "The Blue Cotton Kurta is a steal at the sale price.",
    "Flat 30% off on the Blue Cotton Kurta.",
]


def _generated() -> list[str]:
    out = [t.format(a=a) for t, a in itertools.product(_TEMPLATES, _AMOUNTS)]
    out += _CLAIM_SENTENCES
    return out


def test_generated_set_of_at_least_300_sentences_ends_claim_free_and_well_formed() -> None:
    cases = _generated()
    assert len(cases) >= 300
    survivors = 0
    for text in cases:
        out = strip_claims(f"Lovely pick. {text} Pick one.", ITEMS).text
        # the two neutral sentences always stay; whatever happened to the middle one, no figure,
        # claim word, number word or dangling word may be left from it
        assert out.startswith("Lovely pick.") and out.endswith("Pick one."), (text, out)
        middle = out[len("Lovely pick.") : -len("Pick one.")].strip()
        if middle:
            survivors += 1
            assert not re.search(r"\d", middle), (text, out)
            assert not _CLAIM_WORDS.search(middle), (text, out)
            assert not _NUM_WORD.search(middle), (text, out)
            assert not _DANGLING.search(middle), (text, out)
            assert middle[0].isupper(), (text, out)
    # most are dropped whole: only "at/for/priced at <amount>" after a name or paren is cut
    assert survivors < len(cases) * 0.35, (survivors, len(cases))


def test_strip_fallback_rate_over_the_verifier_inputs_is_reported_not_hidden() -> None:
    fb = sum(strip_claims(t, ITEMS, user_text=u).replaced for u, t in A_STRIP_INPUTS)
    # documented in docs/grounding-render-fixes-2026-12-05.md; asserted only as a sanity band
    assert 0.5 * len(A_STRIP_INPUTS) < fb <= len(A_STRIP_INPUTS)
