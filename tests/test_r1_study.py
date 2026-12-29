"""The run rules, blind judging and counting of the R1 failure study (evals/r1/study). Offline."""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

STUDY = Path(__file__).resolve().parents[1] / "evals" / "r1" / "study"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"r1_study_{name}", STUDY / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


rd, jd, tx = _load("run_dev"), _load("judge"), _load("taxonomy")
NOW = datetime(2026, 12, 29, 22, 0, tzinfo=timezone.utc)


def _call(model: str = rd.MODEL, tokens: int = 1000) -> dict[str, Any]:
    msg = {"event": "llm_call", "model": model, "input_tokens": tokens, "output_tokens": 0}
    return {"jsonPayload": {"msg": json.dumps(msg)}}


def _run(tmp: Path, logs: list[list[dict]], limit: int = 3, now=lambda: NOW, **res: Any):  # noqa: ANN001, ANN202
    sent: list[str] = []
    feed = iter(logs)

    def ask(token: str, query: str) -> dict[str, Any]:
        sent.append(query)
        return {"answer": "a", "cards": [], "error": None, "latency_ms": 1, **res}

    ok = lambda: [{"createdAt": now().isoformat(), "conclusion": "success", "seconds": 600}]  # noqa: E731
    end = rd.run(
        tmp / "t.jsonl", limit, lambda since: next(feed), ask, lambda: "s", ok, now, lambda s: None
    )  # fmt: skip
    return end, sent


def test_the_order_is_fixed_and_only_the_120_are_used() -> None:
    ids = [q["id"] for q in rd.dev_queries()]
    assert len(ids) == len(set(ids)) == 120 and ids != sorted(ids)
    assert ids == [q["id"] for q in rd.dev_queries()]
    for f in STUDY.glob("*.py"):
        assert "heldout" not in f.read_text(encoding="utf-8")


def test_a_changed_query_file_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "d.jsonl").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(rd, "DEV", tmp_path / "d.jsonl")
    with pytest.raises(rd.Stop):
        rd.dev_queries()


def test_nothing_is_sent_after_an_unclean_window(tmp_path: Path) -> None:
    for bad in (
        _call("openai/gpt-oss-120b"),
        {"jsonPayload": {"msg": "Groq 429 rate limit"}},
        {"jsonPayload": {"msg": "llm_fallback_served"}},
        {"httpRequest": {"status": 429}},
    ):
        end, sent = _run(tmp_path, [[bad]])
        assert end.startswith("stopped") and sent == []


def test_a_fallback_or_the_token_limit_ends_the_day(tmp_path: Path) -> None:
    end, sent = _run(tmp_path, [[], [_call("qwen/qwen3-32b")]])
    assert "qwen" in end and len(sent) == 1
    end, sent = _run(tmp_path / "..", [[], [_call(tokens=rd.MAX_TOKENS)]])
    assert "tokens used" in end and len(sent) == 1


def test_at_most_forty_a_day_and_the_next_day_continues(tmp_path: Path) -> None:
    end, first = _run(tmp_path, [[]] * 60, limit=99)
    assert len(first) == 40 and end.startswith("finished")
    assert _run(tmp_path, [[]] * 3, limit=99)[1] == []
    _, second = _run(tmp_path, [[]] * 60, limit=99, now=lambda: NOW + timedelta(days=1))
    assert len(second) == 40 and not set(first) & set(second)


def test_a_new_utc_day_during_the_run_stops_it(tmp_path: Path) -> None:
    times = [NOW] * 3  # the start, the canary and the first query; then the next day
    later = NOW + timedelta(hours=3)
    end, sent = _run(tmp_path, [[]] * 5, now=lambda: times.pop() if times else later)
    assert "new UTC day" in end and len(sent) == 1


def test_the_newest_canary_of_the_day_must_have_passed() -> None:
    def runs(*days_and_ends: tuple[int, str], seconds: int = 600) -> list[dict[str, Any]]:
        return [
            {"createdAt": (NOW - timedelta(hours=h)).isoformat(), "conclusion": c, "seconds": seconds}
            for h, c in days_and_ends
        ]

    rd.canary_or_stop(runs((1, "success"), (5, "failure"), (30, "failure")), NOW)
    skipped = runs((1, "success"), seconds=1)
    rd.canary_or_stop(skipped + runs((5, "success")), NOW)
    for bad in (runs(), skipped, skipped + runs((5, "failure")), runs((23, "success")), runs((1, "failure"), (5, "success")), runs((1, ""))):
        with pytest.raises(rd.Stop):
            rd.canary_or_stop(bad, NOW)


def test_a_demo_limit_is_no_result(tmp_path: Path) -> None:
    end, sent = _run(tmp_path, [[]] * 5, capped=True)
    assert "demo limit" in end and len(sent) == 1 and not (tmp_path / "t.jsonl").exists()


def test_the_judge_sees_the_exchange_and_nothing_else() -> None:
    template = (STUDY / "judge_prompt.txt").read_text(encoding="utf-8")
    card = {"display_name": "Kurta {n}", "price_inr": 900, "article_id": "77", "score": 0.5, "store": "libas"}
    row = {"id": "r1-1", "query": "kurta {cards}", "answer": "Here {query}", "cards": [card]}
    system, user = jd.render(row, template)
    assert "kurta {cards}" in user and "Here {query}" in user and "Kurta {n}" in user
    for hidden in ("77", "0.5", "r1-1", "StyleMaitri", "failure"):
        assert hidden not in user + system
    assert all(f'"{c}"' in system for c in jd.CLASSES)
    assert all(f"`{c}`" in (STUDY / "RUBRIC.md").read_text(encoding="utf-8") for c in jd.CLASSES)


def test_an_outfit_answer_is_judged_as_the_page_shows_it() -> None:
    """The page adds the look's explanation, and the partner's look as a second message."""
    row = {
        "answer": "**His look**",
        "cards": [{"prod_name": "Kurta"}],
        "final_state": {
            "outfit_rationale": "The green kurta anchors it.",
            "partner_look": {
                "look_title": "Her look",
                "outfit_rationale": "Beige meets green.",
                "items": [{"prod_name": "Anarkali"}, {"prod_name": "Juttis"}],
            },
        },
    }
    answer, cards = jd.shown(row)
    assert answer == (
        "**His look**\nThe green kurta anchors it.\n\n"
        "**Her look** (products 2 to 3)\nBeige meets green."
    )
    assert [c["prod_name"] for c in cards] == ["Kurta", "Anarkali", "Juttis"]
    plain = {"answer": "Two sarees.", "cards": [{"prod_name": "Saree"}], "final_state": None}
    assert jd.shown(plain) == ("Two sarees.", plain["cards"])


def _verdict(*true: str) -> dict[str, Any]:
    return {**{c: c in true for c in jd.CLASSES}, "cards_check": "", "text_check": ""}


QUERY = {
    "stratum": "budget",
    "judge_consensus": {"gender": "women", "has_budget": True, "budget_inr": 1000},
}


def test_two_of_three_judges_make_a_class() -> None:
    row = {"id": "x", "query": "q", "answer": "a", "error": None, "cards": [{"price_inr": 1000}]}
    votes = [_verdict("wrong_item"), _verdict("wrong_item", "incomplete"), _verdict()]
    got = tx.classify(row, QUERY, votes, {})
    assert got["classes"] == ["wrong_item"] and got["judged"]
    assert tx.classify(row, QUERY, votes[:1], {})["judged"] is False
    row["cards"].append({"price_inr": 1001})
    assert "card_over_budget" in tx.classify(row, QUERY, votes, {})["classes"]
    assert tx.classify({**row, "cards": []}, QUERY, votes, {})["classes"][0] == "no_products"
    assert tx.classify({**row, "error": "x"}, QUERY, [], {})["classes"][0] == "error"
    busy = {**row, "answer": tx.canary.LLM_BUSY_MESSAGE}
    assert tx.classify(busy, QUERY, votes, {})["classes"][0] == "error"


def test_a_stale_row_is_unlisted_or_sold_out() -> None:
    fresh = {"s": {"listed": {"a", "b"}, "sold_out": {"2"}}}
    card = {"store": "s", "pdp_handle": "a", "article_id": "1"}
    assert tx.is_stale(card, fresh) is False
    assert tx.is_stale({**card, "article_id": "2"}, fresh) is True
    assert tx.is_stale({**card, "pdp_handle": "gone"}, fresh) is True
    assert tx.is_stale({**card, "store": "other"}, fresh) is None


def test_agreement_and_interval() -> None:
    assert tx.fleiss([[True] * 3, [False] * 3]) == pytest.approx(1.0)
    assert tx.fleiss([[True, True, False], [False, False, True]]) == pytest.approx(-1 / 3)
    assert tx.fleiss([[False] * 3] * 4) is None
    lo, hi = tx.wilson(10, 40)
    assert (round(lo, 3), round(hi, 3)) == (0.142, 0.402)
