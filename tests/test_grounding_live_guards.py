"""Live-eval guards in the grounding harness: usage tap, stop rules, prompts file. No network."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from evals.grounding import run as harness

PRIMARY = "openai/gpt-oss-20b"


def test_stop_reason_passes_primary_only_calls() -> None:
    ev = [{"event": "llm_call", "model": PRIMARY, "input_tokens": 10, "output_tokens": 5}]
    assert harness.stop_reason(ev, PRIMARY) is None
    assert harness.stop_reason([], PRIMARY) is None


def test_stop_reason_trips_on_fallback_model_failed_attempt_and_429() -> None:
    assert "non-primary" in (
        harness.stop_reason([{"event": "llm_call", "model": "qwen/qwen3-32b"}], PRIMARY) or ""
    )
    assert harness.stop_reason([{"event": "llm_attempt_failed", "status": 429}], PRIMARY)
    assert harness.stop_reason([{"event": "llm_fallback_served"}], PRIMARY)
    assert harness.stop_reason([{"event": "llm_busy_message"}], PRIMARY)


def test_usage_tap_collects_json_events_and_ignores_prose() -> None:
    tap = harness.UsageTap()
    lg = logging.getLogger("src.llm.client")
    old_level = lg.level
    tap.install()
    try:
        lg.info(json.dumps({"event": "llm_call", "model": PRIMARY, "input_tokens": 3}))
        lg.info("not json")
        lg.info(json.dumps({"no_event_key": 1}))
    finally:
        lg.removeHandler(tap)
        lg.setLevel(old_level)
    assert [e["event"] for e in tap.events] == ["llm_call"]


def test_prompts_file_replaces_fixture_prompts(tmp_path: Path) -> None:
    f = tmp_path / "p.json"
    f.write_text(
        json.dumps({"set": "x", "cases": [{"id": "q1", "category": "c", "prompt": "hi"}]}),
        encoding="utf-8",
    )
    cases = harness.load_cases(f)
    assert cases == [{"id": "q1", "category": "c", "prompt": "hi", "set": "x"}]
    assert len(harness.load_cases()) == 150


def test_live15_fixture_is_fifteen_unique_prompts() -> None:
    cases = harness.load_cases(harness.FIXTURES / "grounding_live15.json")
    assert len(cases) == 15 and len({c["id"] for c in cases}) == 15
    assert sum(c["category"].startswith("bait") for c in cases) == 3
