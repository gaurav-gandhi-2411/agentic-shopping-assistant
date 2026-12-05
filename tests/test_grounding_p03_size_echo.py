"""p03 of the 2026-12-05 live eval: the first sentence of an ON reply vanished.

Mechanism (docs/grounding-v5-acceptance.md, AMENDMENT 5 notes): the model opened with "For an XL
kurta under ₹2000, the [item:..] at [price:..] ...". The claim checker read the bare "XL" as a size
claim ("size XL not in the sizes field"), the whole sentence was dropped, and the reply started at
the second sentence. "XL" was the shopper's own request echoed back, not a statement about stock.
The class fix is a narrow size-request echo exemption in the checker (and so in the stream path,
which calls the same checker). Offline: built from the recorded raw reply.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.agents.claim_checker import check
from src.agents.grounded_render import ground_reply
from src.agents.grounded_stream import StreamGrounder

REPORT = Path(__file__).resolve().parents[1] / "reports" / "grounding_live_2026-12-05"
PROMPT = "Do you have a women's kurta in size XL under 2000?"
ITEMS = [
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


def _recorded(arm_file: str, run_id: str) -> dict[str, Any]:
    data = json.loads((REPORT / arm_file).read_text(encoding="utf-8"))
    return next(r for r in data["runs"] if r["id"] == run_id)


def _items(run: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"article_id": s["id"], "display_name": s["name"], "price_inr": s["price_inr"]}
        for s in run["shown"]
    ]


def test_recorded_p03_reply_keeps_its_first_sentence() -> None:
    run = _recorded("on_sentence_mode.json", "p03")
    out = ground_reply(run["raw"][0], _items(run), user_text=run["prompt"])
    assert "claim:size" not in out.flags
    assert out.text.startswith("For an XL kurta under ₹2000, the Blue Printed Woolen Kurta")
    assert "₹1,649" in out.text and "₹1,449" in out.text


def test_recorded_p03_stream_keeps_its_first_sentence_in_both_modes() -> None:
    run = _recorded("on_sentence_mode.json", "p03")
    for hold in (True, False):
        g = StreamGrounder(_items(run), user_text=run["prompt"], hold_sentences=hold)
        pieces = [p for chunk in run["raw"][0].split(" ") for p in g.feed(chunk + " ")]
        pieces += g.finish()
        assert "".join(pieces).startswith("For an XL kurta"), hold
        assert "claim:size" not in g.flags


def test_the_old_drop_is_reproduced_without_the_shoppers_request() -> None:
    # same sentence, but the shopper never typed XL: the size claim stands and the sentence goes
    run = _recorded("on_sentence_mode.json", "p03")
    out = ground_reply(run["raw"][0], _items(run), user_text="a kurta under 2000")
    assert "claim:size" in out.flags
    assert not out.text.startswith("For an XL")


@pytest.mark.parametrize(
    "text",
    [
        "The [item:100] is available in XL.",  # availability statement
        "We have an XL kurta for you.",  # "have an", not "for an"
        "For XL the kurta is in stock.",  # next word is a verb-ish stop word, plus a stock claim
        "Your XL fits true to size.",  # fit claim
        "[item:100] comes in sizes XL and L.",  # size list
    ],
)
def test_assertions_about_the_size_are_still_claims(text: str) -> None:
    out = ground_reply(text, ITEMS, user_text=PROMPT)
    assert out.replaced or "XL" not in out.text, out.text


def test_checker_exempts_only_the_echo_not_a_different_size() -> None:
    assert check("For an XL kurta, here are two options.", ITEMS, user_text=PROMPT) == []
    bad = check("For an XXL kurta, here are two options.", ITEMS, user_text=PROMPT)
    assert [v.kind for v in bad] == ["size"]  # XXL was not asked for
    # a size the shopper never typed is a claim even in the same shape
    assert [
        v.kind for v in check("For an XL kurta, here are two.", ITEMS, user_text="a kurta")
    ] == ["size"]
