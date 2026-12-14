"""PRICE_STRIP wiring: the WS stream and the non-streaming respond node (default off)."""

from __future__ import annotations

import pytest

import src.agents.grounded_render as gr
from src.agents.price_strip import STRIP_FALLBACK
from tests.test_grounded_render import (  # noqa: F401 - _ws is a fixture used by name
    _LLM,
    _EmptyStreamRetryLLM,
    _run_respond_node,
    _ws,
    _ws_turn,
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PRICE_STRIP", raising=False)


CHUNKS = ["Love the Test Jacket ", "at ₹1,999. ", "It is in stock now. ", "Pick one."]


@pytest.mark.usefixtures("_ws")
def test_default_off_streams_the_model_tokens_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(gr.KILL_SWITCH_ENV, "0")
    frames, final = _ws_turn(_LLM("", chunks=CHUNKS))
    assert frames == CHUNKS and final == "".join(CHUNKS)


@pytest.mark.usefixtures("_ws")
def test_ws_strip_removes_claims_and_what_is_sent_is_what_is_persisted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(gr.KILL_SWITCH_ENV, "0")
    monkeypatch.setenv("PRICE_STRIP", "1")
    frames, final = _ws_turn(_LLM("", chunks=CHUNKS))
    assert final == "Love the Test Jacket. Pick one."
    assert "".join(frames) == final
    assert "₹" not in "".join(frames) and "stock" not in "".join(frames)


@pytest.mark.usefixtures("_ws")
def test_ws_strip_is_read_per_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(gr.KILL_SWITCH_ENV, "0")
    monkeypatch.setenv("PRICE_STRIP", "1")
    _, on = _ws_turn(_LLM("", chunks=CHUNKS))
    monkeypatch.setenv("PRICE_STRIP", "0")
    _, off = _ws_turn(_LLM("", chunks=CHUNKS))
    assert "₹" not in on and "₹1,999" in off


@pytest.mark.usefixtures("_ws")
def test_ws_strip_on_top_of_grounded_rendering_drops_the_rendered_prices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRICE_STRIP", "1")  # grounding stays on (default)
    frames, final = _ws_turn(_LLM("", chunks=["Love [item:1] ", "at [price:1]. ", "Pick one."]))
    assert final == "Love Test Jacket. Pick one." and "".join(frames) == final


@pytest.mark.usefixtures("_ws")
def test_ws_strip_all_claims_serves_the_claim_free_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(gr.KILL_SWITCH_ENV, "0")
    monkeypatch.setenv("PRICE_STRIP", "1")
    frames, final = _ws_turn(_LLM("", chunks=["It is in stock now. ", "Only 2 left!"]))
    assert final == STRIP_FALLBACK and "".join(frames) == final


@pytest.mark.usefixtures("_ws")
def test_ws_empty_stream_retry_text_is_stripped_too(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(gr.KILL_SWITCH_ENV, "0")
    monkeypatch.setenv("PRICE_STRIP", "1")
    frames, final = _ws_turn(_EmptyStreamRetryLLM("Love the Test Jacket at ₹1,999. Pick one."))
    assert final == "Love the Test Jacket. Pick one." and "".join(frames) == final


def test_respond_node_strips_when_on_and_leaves_the_text_alone_when_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(gr.KILL_SWITCH_ENV, "0")
    text = "Riviera Cotton Sundress at ₹2,999 is lovely. Pick one."
    assert _run_respond_node(_LLM(text)) == text
    monkeypatch.setenv("PRICE_STRIP", "1")
    assert _run_respond_node(_LLM(text)) == "Riviera Cotton Sundress is lovely. Pick one."
