"""Blind pairs flag a side that is exactly a template-fallback string (it could reveal the arm)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from src.agents.grounding import GROUNDED_FALLBACK_EMPTY, grounded_fallback_reply
from src.agents.price_strip import STRIP_FALLBACK

_SPEC = importlib.util.spec_from_file_location(
    "grounding_blind_pairs",
    Path(__file__).resolve().parents[1] / "scripts" / "grounding_blind_pairs.py",
)
assert _SPEC and _SPEC.loader
pairs = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pairs)


def _report(texts: dict[str, str]) -> dict[str, Any]:
    return {
        "prompt_set_hash": "h",
        "runs": [
            {"id": k, "path": "ws", "http_ok": True, "text": v, "prompt": k, "shown": []}
            for k, v in texts.items()
        ],
    }


def test_template_fallback_sides_are_flagged_in_the_key_and_the_judge_file_is_unchanged() -> None:
    template = grounded_fallback_reply([{"display_name": "Blue Kurta", "price_inr": 999}])
    off = _report({"p1": "A lovely kurta pick.", "p2": "Another nice pick.", "p3": "Fine."})
    cand = _report({"p1": template, "p2": STRIP_FALLBACK, "p3": "Fine indeed."})
    samples, key = pairs.build_pairs(off, cand, "off-strip", 42)
    assert len(samples) == 3
    assert sorted(key["fallback_pairs"].values()) == [["off-strip"], ["off-strip"]]
    shown = " ".join(s["reply_A"] + s["reply_B"] for s in samples)
    assert template in shown and STRIP_FALLBACK in shown  # not altered, only flagged
    assert pairs.tally(key, {sid: "tie" for sid in key["pairs"]})["fallback_pairs"] == 2


def test_is_fallback_text_recognises_all_three_templates_and_nothing_else() -> None:
    assert pairs.is_fallback_text(GROUNDED_FALLBACK_EMPTY)
    assert pairs.is_fallback_text(STRIP_FALLBACK)
    assert pairs.is_fallback_text(
        "Here are the closest matches I found: Blue Kurta (₹9). Tap any item."
    )
    assert not pairs.is_fallback_text("These are the closest matches we have for a kurta.")
