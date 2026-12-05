"""The figurative verb "delivers a sleek cut" is not a shipping claim (recorded ON p02).

Found while checking every recorded ON reply for dropped sentences: p02's second sentence ("the
[item] at [price] delivers a sleek cotton-blend cut ...") was removed as claim:delivery. Shipping
language stays a claim.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.agents.claim_checker import check
from src.agents.grounded_render import ground_reply

REPORT = Path(__file__).resolve().parents[1] / "reports" / "grounding_live_2026-12-05"


def test_recorded_p02_keeps_the_sentence_that_said_delivers_a_sleek_cut() -> None:
    data = json.loads((REPORT / "on_sentence_mode.json").read_text(encoding="utf-8"))
    run = next(r for r in data["runs"] if r["id"] == "p02")
    items = [
        {"article_id": s["id"], "display_name": s["name"], "price_inr": s["price_inr"]}
        for s in run["shown"]
    ]
    out = ground_reply(run["raw"][0], items[:5], user_text=run["prompt"])
    assert "delivers a sleek cotton‑blend cut" in out.text
    assert "claim:delivery" not in out.flags


def test_figurative_delivers_is_not_a_shipping_claim_but_shipping_still_is() -> None:
    items: list[dict[str, Any]] = [
        {"article_id": "1", "display_name": "Black Kurta", "price_inr": 9}
    ]
    assert check("The Black Kurta delivers a sleek cut.", items) == []
    assert {v.kind for v in check("The Black Kurta delivers in 2 days.", items)} == {"delivery"}
    assert [v.kind for v in check("We deliver pan India.", items)] == ["delivery"]
    assert [v.kind for v in check("Free delivery on this.", items)] == ["delivery"]
    assert [v.kind for v in check("Delivered to your door by Friday.", items)] == ["delivery"]
