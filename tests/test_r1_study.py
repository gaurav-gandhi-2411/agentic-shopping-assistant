"""The run rules, blind judging and counting of the R1 failure study (evals/r1/study). Offline."""

from __future__ import annotations

import importlib.util
import json
import subprocess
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


rd, jd, tx, mp = _load("run_dev"), _load("judge"), _load("taxonomy"), _load("make_pilot")
NOW = datetime(2026, 12, 29, 22, 0, tzinfo=timezone.utc)


def _call(model: str = rd.MODEL, tokens: int = 1000, at: datetime = NOW) -> dict[str, Any]:
    msg = {"event": "llm_call", "model": model, "input_tokens": tokens, "output_tokens": 0}
    return {
        "jsonPayload": {"msg": json.dumps(msg)},
        "timestamp": at.isoformat(),
        "resource": {"labels": {"revision_name": "rev-1"}},
    }


class World:
    """A clock that only ``sleep`` and answers move, the live logs, and what was sent."""

    def __init__(self, tmp: Path, start: datetime = NOW) -> None:
        self.time, self.work, self.ledger = start, tmp / "work", tmp / "ledger.jsonl"
        self.work.mkdir(exist_ok=True)
        self.logs: list[dict[str, Any]] = [_call(at=start - timedelta(hours=1))]  # the canary's call
        self.sent: list[str] = []
        self.asked_logs: list[datetime] = []
        self.answers: dict[int, dict[str, Any]] = {}  # n-th query -> what differs from a good answer
        self.models: dict[int, str] = {}
        self.tokens = 1000
        self.canary = "success"
        self.log_error = 0  # the n-th reading of the logs fails

    def read(self, since: datetime) -> list[dict[str, Any]]:
        self.asked_logs.append(since)
        if len(self.asked_logs) == self.log_error:
            raise rd.Stop("live logs cannot be read")
        return [r for r in self.logs if datetime.fromisoformat(r["timestamp"]) >= since]

    def ask(self, token: str, query: str) -> dict[str, Any]:
        self.sent.append(query)
        n = len(self.sent)
        self.time += timedelta(seconds=4)
        if self.models.get(n, "") != "none":
            self.logs.append(_call(self.models.get(n, rd.MODEL), self.tokens, self.time))
        self.time += timedelta(seconds=1)
        return {"answer": "a", "cards": [], "error": None, "latency_ms": 5000, **self.answers.get(n, {})}

    def sleep(self, seconds: float) -> None:
        self.time += timedelta(seconds=seconds)

    def run(self, limit: int = 3) -> str:
        canaries = [{"createdAt": self.time.isoformat(), "conclusion": self.canary, "seconds": 600}]
        return rd.run(
            self.work, self.ledger, limit, self.read, self.ask, lambda: "s", lambda: canaries,
            lambda: self.time, self.sleep,
        )  # fmt: skip

    def rows(self) -> list[dict[str, Any]]:
        path = self.work / "transcripts.jsonl"
        return [json.loads(x) for x in path.read_text("utf-8").splitlines()] if path.exists() else []

    def checks(self) -> dict[str, dict[str, Any]]:
        return json.loads((self.work / "checks.json").read_text("utf-8"))


def test_the_order_is_fixed_and_only_the_120_are_used() -> None:
    ids = [q["id"] for q in rd.dev_queries()]
    assert len(ids) == len(set(ids)) == 120 and ids != sorted(ids)
    assert ids == [q["id"] for q in rd.dev_queries()]
    held_out = STUDY.parent / "heldout_180.jsonl"
    assert held_out.exists() and rd.DEV.name == "dev_120.jsonl"


def test_no_script_opens_the_held_out_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Watches what is opened, so a name put together from pieces is seen as well."""
    opened: list[str] = []
    real = Path.open

    def spy(self: Path, *a: Any, **k: Any) -> Any:
        opened.append(self.name)
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "open", spy)
    World(tmp_path).run(2)
    assert "dev_120.jsonl" in opened
    assert not [n for n in opened if "held" in n.lower() or "180" in n or "300" in n]


def test_a_changed_query_file_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "d.jsonl").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(rd, "DEV", tmp_path / "d.jsonl")
    with pytest.raises(rd.Stop):
        rd.dev_queries()


@pytest.mark.parametrize(
    "bad",
    [
        _call("openai/gpt-oss-120b"),
        {"jsonPayload": {"msg": "Groq 429 rate limit"}},
        {"jsonPayload": {"msg": "llm_fallback_served"}},
        {"httpRequest": {"status": 429}},
        {"jsonPayload": {"msg": json.dumps({"event": "llm_call", "model": rd.MODEL})}},  # no token count
    ],
)
@pytest.mark.parametrize("ago", [timedelta(minutes=1), timedelta(minutes=14), timedelta(hours=9)])
def test_nothing_is_sent_after_a_fallback_or_429_that_day(
    tmp_path: Path, bad: dict[str, Any], ago: timedelta
) -> None:
    w = World(tmp_path)
    w.logs.append({**bad, "timestamp": (NOW - ago).isoformat()})
    assert w.run().startswith("stopped") and w.sent == []


def test_just_after_midnight_the_last_15_minutes_of_yesterday_count(tmp_path: Path) -> None:
    w = World(tmp_path, datetime(2026, 12, 30, 0, 10, tzinfo=timezone.utc))
    w.logs = [_call(at=w.time - timedelta(minutes=2)), _call("qwen/qwen3-32b", at=w.time - timedelta(minutes=14))]
    assert w.run().startswith("stopped") and w.sent == []


def test_a_number_that_contains_429_is_not_a_429(tmp_path: Path) -> None:
    w = World(tmp_path)
    for msg in ("fetched 4290 rows in 1429 ms", "trace 9f-429-aa", "1,429 rows", "429,100 rows", "took 0.429 s"):
        w.logs.append({"jsonPayload": {"msg": msg}, "timestamp": NOW.isoformat()})
    assert w.run(1).startswith("finished")


def test_empty_logs_are_not_clean_logs(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.logs = []
    assert "no model call" in w.run() and w.sent == []
    w = World(tmp_path)
    w.models = {n: "none" for n in range(1, 9)}  # answers arrive, but the logs do not show them
    assert "no model call" in w.run(8) and len(w.sent) == 2


@pytest.mark.parametrize("msg", ["status 429", "code=429, retry", "HTTP 429.", '{"status":429}', "a,429"])
def test_a_429_in_the_logs_ends_the_day(tmp_path: Path, msg: str) -> None:
    w = World(tmp_path)
    w.logs.append({"jsonPayload": {"msg": msg}, "timestamp": NOW.isoformat()})
    assert "429" in w.run(1) and w.sent == []


def test_an_answer_without_a_log_line_counts_only_once_a_later_model_call_is_in_the_logs(tmp_path: Path) -> None:
    """Some replies are fixed texts that no model wrote. Missing log lines look the same until a later line is there."""
    w = World(tmp_path)
    w.models = {1: "none", 3: "none"}
    assert w.run(3).startswith("finished")
    first, second, third = (r["id"] for r in w.rows())
    assert set(w.checks()) == {first, second}
    assert w.checks()[first]["clean"] and w.checks()[first]["calls"] == 0 and w.checks()[first]["revision"] == "rev-1"
    with pytest.raises(SystemExit, match=third):
        jd.common.usable(w.work)
    w.logs.append(_call(at=w.time))  # any later live call
    rd.check_rows(w.work, w.logs)
    assert w.checks()[third]["clean"] and len(jd.common.usable(w.work)[0]) == 3


def test_an_answer_between_two_revisions_has_no_known_revision(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.models = {1: "none"}
    w.logs[0]["resource"]["labels"]["revision_name"] = "rev-0"
    w.run(2)
    assert [c["revision"] for c in w.checks().values()] == ["unknown", "rev-1"]


def test_a_run_that_was_killed_during_an_answer_goes_on_without_asking_again(tmp_path: Path) -> None:
    w = World(tmp_path)
    good = w.ask

    def killed(token: str, query: str) -> dict[str, Any]:
        good(token, query)
        raise KeyboardInterrupt

    w.ask = killed  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt):
        w.run(1)
    w.ask = good  # type: ignore[method-assign]
    w.sleep(120)
    assert w.run(2).startswith("finished")
    rows = w.rows()
    assert len(rows) == len({r["id"] for r in rows}) == len(set(w.sent)) == 3
    assert "interrupted" in rows[0]["error"] and rows[0]["cards"] == [] and rows[0]["query"] == w.sent[0]
    assert [w.checks()[r["id"]]["clean"] for r in rows] == [False, True, True]  # our failure, not the product's
    assert "interrupted" in w.checks()[rows[0]["id"]]["why"]
    w.run(2)
    assert len(w.rows()) == len(set(w.sent)) == 5


def test_a_run_killed_just_before_sending_asks_the_query_later(tmp_path: Path) -> None:
    w = World(tmp_path)
    q = rd.dev_queries()[0]
    note = {"id": q["id"], "at": NOW.isoformat(), "query": q["query"]}
    (w.work / "sending.json").write_text(json.dumps(note), "utf-8")
    assert w.run(1).startswith("finished")
    assert w.sent == [q["query"]] and [r["error"] for r in w.rows()] == [None]


def test_a_query_that_was_not_sent_is_not_taken_for_an_interrupted_one(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.answers = {1: {"capped": True}}
    w.run()
    w.time += timedelta(days=1)
    w.logs.append(_call(at=w.time))
    w.run(1)
    assert [r["error"] for r in w.rows()] == [None] and w.sent[0] == w.sent[1]


def test_an_answer_of_another_model_is_marked_and_ends_the_day(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.models = {2: "qwen/qwen3-32b"}
    assert "qwen" in w.run(5) and len(w.sent) == 2
    ids = [r["id"] for r in w.rows()]
    assert [w.checks()[i]["clean"] for i in ids] == [True, False]
    assert "qwen" in w.checks()[ids[1]]["why"] and w.checks()[ids[0]]["revision"] == "rev-1"


def test_a_stop_lasts_for_the_day_in_any_folder(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.answers = {1: {"capped": True}}  # leaves no trace in the logs
    assert "limit" in w.run() and w.rows() == []
    w.sleep(3600)
    assert "stopped" in w.run() and len(w.sent) == 1
    w.work = tmp_path / "other"
    w.work.mkdir()
    assert "stopped" in w.run() and len(w.sent) == 1
    w.time += timedelta(days=1)
    w.logs.append(_call(at=w.time))
    assert w.run().startswith("finished") and len(w.sent) == 4  # the refused query is asked again


def test_the_token_limit_is_for_the_day_and_for_all_live_traffic(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.logs.append(_call(tokens=rd.MAX_TOKENS - 1500, at=NOW - timedelta(hours=8)))
    assert "tokens" in w.run(5) and len(w.sent) == 1
    w = World(tmp_path / "..")
    w.logs.append(_call(tokens=rd.MAX_TOKENS, at=NOW - timedelta(hours=8)))
    w.ledger = tmp_path / "new.jsonl"
    assert "tokens" in w.run(5) and w.sent == []


def _rerank(model: str = rd.MODEL, tokens: int | None = 1000) -> dict[str, Any]:
    msg = {"event": "rerank", "outcome": "ok", "model": model, "prompt_tokens": tokens, "completion_tokens": 0 if tokens else None}
    return {**_call(), "jsonPayload": {"msg": json.dumps(msg)}}


def test_the_rerankers_calls_count_too(tmp_path: Path) -> None:
    """They have a log line of their own. On 2026-12-29 they were 45,000 of 164,000 tokens and nothing counted them."""
    assert rd.tokens_or_stop([_call(), _rerank(tokens=500)]) == 1500
    assert rd.tokens_or_stop([_call(), _rerank(tokens=None)]) == 1000  # no reply, no tokens
    with pytest.raises(rd.Stop, match="120b"):
        rd.tokens_or_stop([_call(), _rerank("openai/gpt-oss-120b")])
    w = World(tmp_path)
    w.logs.append(_rerank(tokens=rd.MAX_TOKENS))
    assert "tokens" in w.run(5) and w.sent == []


def test_at_most_twenty_a_day_and_the_next_day_continues(tmp_path: Path) -> None:
    w = World(tmp_path, NOW.replace(hour=3))
    assert w.run(99).startswith("finished") and len(w.sent) == rd.MAX_PER_DAY == 20
    w.run(99)
    assert len(w.sent) == 20
    w.time += timedelta(days=1)
    w.logs.append(_call(at=w.time))
    w.run(99)
    assert len(w.sent) == len(set(w.sent)) == 40


def test_the_daily_limit_and_the_sent_queries_hold_in_another_folder(tmp_path: Path) -> None:
    w = World(tmp_path, NOW.replace(hour=3))
    w.run(5)
    w.work = tmp_path / "other"
    w.work.mkdir()
    assert "not in this folder" in w.run(5) and len(w.sent) == 5


def test_answers_from_before_the_ledger_count(tmp_path: Path) -> None:
    w = World(tmp_path, NOW.replace(hour=3))
    w.run(20)
    w.ledger.unlink()
    w.run(20)
    assert len(w.sent) == 20


def test_a_new_utc_day_during_the_run_stops_it_and_does_not_block_that_day(tmp_path: Path) -> None:
    w = World(tmp_path, NOW.replace(hour=23, minute=57))
    assert "new UTC day" in w.run(5) and len(w.sent) == 2
    w.logs.append(_call(at=w.time))
    assert w.run(2).startswith("finished") and len(w.sent) == 4


def test_queries_are_spaced_and_the_last_answer_is_checked_too(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.models = {3: "openai/gpt-oss-120b"}
    w.run(3)
    at = [datetime.fromisoformat(r["at"]) for r in w.rows()]
    assert rd.SPACING_S >= 110 and all((b - a).total_seconds() >= 110 for a, b in zip(at, at[1:], strict=False))
    assert w.checks()[w.rows()[2]["id"]]["clean"] is False


def test_unreadable_logs_after_a_query_stop_the_day_and_leave_it_unchecked(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.log_error = 2
    assert "cannot be read" in w.run() and len(w.sent) == 1
    with pytest.raises(SystemExit, match="not checked"):
        jd.common.usable(w.work)
    assert "stopped" in w.run() and len(w.sent) == 1
    rd.check_rows(w.work, w.logs)  # what --check does later
    assert [r["id"] for r in jd.common.usable(w.work)[0]] == [w.rows()[0]["id"]]


def test_the_canary_comes_first(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.canary = "failure"
    assert "canary" in w.run() and w.sent == []
    w.canary = "success"
    assert w.run().startswith("finished")  # nothing had been sent: that was no stop for the day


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


class Sock:
    def close(self) -> None:
        """Nothing to close."""


def _live(monkeypatch: pytest.MonkeyPatch, *frames: dict[str, Any]) -> None:
    feed = iter(frames)
    monkeypatch.setattr(rd.canary, "http_post_json", lambda *a, **k: {"ticket": "t"})
    monkeypatch.setattr(rd.canary, "ws_connect", lambda *a: Sock())
    monkeypatch.setattr(rd.canary, "ws_send_text", lambda *a: None)
    monkeypatch.setattr(rd.canary, "ws_recv_text", lambda *a: json.dumps(next(feed)))


def test_ask_reads_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    card = {"article_id": "1"}
    _live(
        monkeypatch, {"type": "items", "items": [card]}, {"type": "token", "text": "Two "},
        {"type": "token", "text": "kurtas"}, {"type": "done", "final_state": {"response": "x"}},
    )  # fmt: skip
    got = rd.ask("https://x", "t", "q")
    assert (got["answer"], got["cards"], got["error"]) == ("Two kurtas", [card], None)
    assert not got.get("capped")


def test_every_kind_of_429_from_the_product_is_a_limit_and_not_an_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(message: str, status: int | None) -> Any:
        def boom(*a: Any, **k: Any) -> Any:
            raise rd.canary.CanaryError(message, status)

        return boom

    for code in rd.canary.CAP_CODES:
        _live(monkeypatch, {"type": "error", "code": code})
        assert rd.ask("https://x", "t", "q")["capped"]
    _live(monkeypatch)
    monkeypatch.setattr(rd.canary, "ws_connect", refuse("WS handshake rejected: HTTP/1.1 429 Too Many", None))
    assert rd.ask("https://x", "t", "q")["capped"]
    monkeypatch.setattr(rd.canary, "http_post_json", refuse("POST /auth/ws-ticket returned HTTP 429: x", 429))
    assert rd.ask("https://x", "t", "q")["capped"]
    monkeypatch.setattr(rd.canary, "http_post_json", refuse("POST /auth/ws-ticket returned HTTP 503: x", 503))
    got = rd.ask("https://x", "t", "q")
    assert got["error"] and not got.get("capped")


def _shell(monkeypatch: pytest.MonkeyPatch, *answers: Any) -> list[list[str]]:
    calls: list[list[str]] = []
    feed = iter(answers)

    def fake(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[bytes]:
        calls.append(cmd)
        got = next(feed)
        if isinstance(got, Exception):
            raise got
        return subprocess.CompletedProcess(cmd, 0, got if isinstance(got, bytes) else json.dumps(got).encode())

    monkeypatch.setattr(rd.subprocess, "run", fake)
    monkeypatch.setattr(rd.shutil, "which", lambda name: name)
    return calls


def test_the_live_logs_are_asked_for_everything_that_matters(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _shell(monkeypatch, [_call()])
    assert len(rd.read_logs(NOW, "me@example.com")) == 1
    what = calls[0][3]
    for part in (
        'service_name="asa-stylist-api"', f'timestamp>="{NOW.isoformat()}"', 'msg:"llm_call"', 'msg:"rerank"', 'msg:"429"',
        'msg:"fallback"', "httpRequest.status=429",
    ):  # fmt: skip
        assert part in what
    assert "--account=me@example.com" in calls[0] and f"--limit={rd.LOG_LIMIT}" in calls[0]
    assert "timestamp<=" not in what
    again = _shell(monkeypatch, [_call()])
    rd.read_logs(NOW, "me@example.com", NOW + timedelta(hours=1))
    assert f'timestamp<="{(NOW + timedelta(hours=1)).isoformat()}"' in again[0][3]


def test_logs_that_are_cut_off_or_unreadable_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    failed = subprocess.CalledProcessError(1, "gcloud")
    for bad in ([_call()] * rd.LOG_LIMIT, {"a": 1}, b"not json", failed, OSError("x")):
        _shell(monkeypatch, bad)
        with pytest.raises(rd.Stop):
            rd.read_logs(NOW, "me@example.com")


def test_canary_runs_measures_the_query_step(monkeypatch: pytest.MonkeyPatch) -> None:
    listed = [{"databaseId": 7, "createdAt": NOW.isoformat(), "conclusion": "success"}]
    step = {"name": "Run canary queries", "startedAt": "2026-12-29T02:00:00Z", "completedAt": "2026-12-29T02:05:00Z"}
    _shell(monkeypatch, listed, {"jobs": [{"steps": [{"name": "Set up"}, step]}]})
    assert rd.canary_runs()[0]["seconds"] == 300
    for bad in ([{**listed[0]}, {"jobs": []}], [OSError("x")]):
        _shell(monkeypatch, *([listed, bad[1]] if len(bad) == 2 else bad))
        with pytest.raises(rd.Stop):
            rd.canary_runs()


def test_every_script_refuses_a_folder_inside_a_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inside, mf = STUDY / "x", _load("make_freshness")
    other = tmp_path / "repo"
    (other / ".git").mkdir(parents=True)
    for folder in (inside, other / "deep"):
        for call in (
            lambda f=folder: rd.main(["--work-dir", str(f), "--account", "a"]),
            lambda f=folder: jd.main(["--work-dir", str(f), "--model", jd.JUDGES[0]]),
            lambda f=folder: tx.main(["--work-dir", str(f)]),
            lambda f=folder: mp.main([str(f)]),
            lambda f=folder: mf.main(["--fetch-dir", str(tmp_path), "--out", str(f / "f.json")]),
        ):
            with pytest.raises(SystemExit, match="outside"):
                call()
    assert not inside.exists() and not (other / "deep").exists()


def test_the_command_checks_old_answers_without_sending(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = World(tmp_path)
    w.run(2)
    (w.work / "checks.json").unlink()
    asked = []
    monkeypatch.setattr(rd, "read_logs", lambda *a: asked.append(a) or w.logs)
    monkeypatch.setattr(rd, "run", None)
    assert rd.main(["--work-dir", str(w.work), "--account", "a", "--check"]) == 0
    assert len(w.checks()) == 2
    first, last = (datetime.fromisoformat(w.rows()[i]["at"]) for i in (0, 1))
    assert asked == [(first - rd.CLEAN_WINDOW, "a", last + rd.CHECK_AFTER)]  # long enough to see the next canary


def test_the_command_says_why_old_answers_cannot_be_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    w = World(tmp_path)
    w.run(1)
    (w.work / "checks.json").unlink()

    def cut(*a: Any) -> list[dict[str, Any]]:
        raise rd.Stop("live logs are not complete")

    monkeypatch.setattr(rd, "read_logs", cut)
    assert rd.main(["--work-dir", str(w.work), "--account", "a", "--check"]) == 1
    assert "not complete" in capsys.readouterr().out


def _folder(tmp: Path, rows: list[dict[str, Any]], unclean: tuple[str, ...] = ()) -> Path:
    (tmp / "transcripts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    checks = {r["id"]: {"clean": r["id"] not in unclean, "why": "", "calls": 1, "revision": "rev-1"} for r in rows}
    (tmp / "checks.json").write_text(json.dumps(checks), "utf-8")
    return tmp


def _row(i: str, **kw: Any) -> dict[str, Any]:
    return {"id": i, "at": NOW.isoformat(), "query": "q", "answer": "a", "cards": [], "error": None, "latency_ms": 1, **kw}


def _judged(work: Path, model: str = jd.JUDGES[0]) -> list[dict[str, Any]]:
    path = work / f"judge_{model.replace(':', '_').replace('.', '')}.jsonl"
    return [json.loads(x) for x in path.read_text("utf-8").splitlines()] if path.exists() else []


def test_only_checked_complete_answers_of_the_right_model_are_judged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = _folder(tmp_path, [_row("a"), _row("b"), _row("c", error="timeout")], unclean=("b",))
    monkeypatch.setattr(jd, "ask", lambda *a: _verdict())
    args = ["--work-dir", str(work), "--model", jd.JUDGES[0]]
    assert jd.main(args) == 0
    assert [v["id"] for v in _judged(work)] == ["a"]
    with (work / "transcripts.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(_row("d")) + "\n")
    with pytest.raises(SystemExit, match="not checked"):
        jd.main(args)


def test_a_judge_that_is_down_is_asked_again_and_an_invalid_verdict_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = _folder(tmp_path, [_row("a"), _row("b")])
    args = ["--work-dir", str(work), "--model", jd.JUDGES[0]]

    def down(*a: Any) -> dict[str, Any]:
        raise ConnectionRefusedError("no server")

    monkeypatch.setattr(jd, "ask", down)
    assert jd.main(args) == 1 and _judged(work) == []

    def invalid(*a: Any) -> dict[str, Any]:
        raise jd.InvalidVerdict("incomplete verdict")

    monkeypatch.setattr(jd, "ask", invalid)
    assert jd.main(args) == 0 and [v["judge"] for v in _judged(work)] == [None, None]


def test_a_broken_reply_of_the_server_is_no_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    import io

    for body, kind in (
        (b"{}", OSError), (b"<html>", OSError),
        (json.dumps({"message": {"content": "{}"}}).encode(), jd.InvalidVerdict),
        (json.dumps({"message": {"content": "no json"}}).encode(), jd.InvalidVerdict),
    ):  # fmt: skip
        monkeypatch.setattr(jd.urllib.request, "urlopen", lambda *a, b=body, **k: io.BytesIO(b))
        with pytest.raises(kind):
            jd.ask("m", "s", "u")


def test_verdicts_of_another_prompt_are_not_mixed_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work = _folder(tmp_path, [_row("a"), _row("b")])
    old = {"id": "a", "model": jd.JUDGES[0], "judge": _verdict(), "error": None, "prompt_sha": "old"}
    (work / "judge_qwen25_14b.jsonl").write_text(json.dumps(old) + "\n", "utf-8")
    monkeypatch.setattr(jd, "ask", lambda *a: _verdict())
    with pytest.raises(SystemExit, match="another version"):
        jd.main(["--work-dir", str(work), "--model", jd.JUDGES[0]])


def test_the_pilot_never_overwrites_real_answers(tmp_path: Path) -> None:
    work = _folder(tmp_path, [_row("r1-001")])
    before = (work / "transcripts.jsonl").read_bytes()
    with pytest.raises(SystemExit, match="real"):
        mp.main([str(work)])
    assert (work / "transcripts.jsonl").read_bytes() == before
    fresh = tmp_path / "pilot"
    assert mp.main([str(fresh)]) == 0 and mp.main([str(fresh)]) == 0
    assert len(jd.common.usable(fresh)[0]) == len(mp.CASES)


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


def test_more_options_and_empty_places_are_named_as_on_the_page() -> None:
    look, extra = {"prod_name": "Kurta"}, [{"prod_name": "Juttis"}, {"prod_name": "Mojaris"}]
    note = {"slot": "outer_layer", "reason": "nothing suitable for men"}
    row = {
        "answer": "**Look**",
        "cards": [look, *extra],
        "final_state": {
            "outfit_variants": [{"items": [look], "suppressed_slots": [note]}],
            "more_options": extra,
            "more_options_budget_inr": 3000,
        },
    }
    text, cards = jd.shown(row)
    assert "**More options under ₹3,000** (products 2 to 3)" in text and cards == [look, *extra]
    assert "Outer Layer — nothing suitable for men" in text
    del row["final_state"]["more_options_budget_inr"]  # then the page leaves the options out
    text, cards = jd.shown(row)
    assert "More options" not in text and cards == [look]


def test_a_card_reads_as_on_the_page() -> None:
    card = {
        "prod_name": "Printed Kurta", "display_name": "Printed Kurta (Yellow kurta)", "product_type": "kurta",
        "gender": "men", "colour": "yellow", "price_inr": 900, "store_display": "Libas",
    }  # fmt: skip
    line = jd.card_line(1, card)
    assert line == "1. Printed Kurta | type: kurta | for: men | colour: yellow | Rs 900 | store: Libas"
    assert jd.card_line(1, {**card, "over_budget": True}).endswith("| marked: Over budget")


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


def test_the_table_counts_only_what_may_be_counted(tmp_path: Path) -> None:
    ids = [q["id"] for q in rd.dev_queries()][:5]
    rows = [_row(i, cards=[{"price_inr": 1, "prod_name": "x"}]) for i in ids]
    work = _folder(tmp_path, rows, unclean=(ids[4],))
    yes, no = _verdict("wrong_item"), _verdict()
    votes = {  # the fourth has two verdicts only: judged, but not part of the agreement
        jd.JUDGES[0]: [yes, no, yes, yes],
        jd.JUDGES[1]: [yes, no, no, yes],
        jd.JUDGES[2]: [yes, no, yes, None],
    }
    for m, vs in votes.items():
        path = work / f"judge_{m.replace(':', '_').replace('.', '')}.jsonl"
        lines = [{"id": i, "model": m, "judge": v, "prompt_sha": "s"} for i, v in zip(ids, vs, strict=False)]
        path.write_text("".join(json.dumps(x) + "\n" for x in lines), "utf-8")
    assert tx.main(["--work-dir", str(work)]) == 0
    got = json.loads((work / "taxonomy.json").read_text("utf-8"))
    assert (got["transcripts"], got["left_out"], got["unjudged"]) == (4, [ids[4]], 0)
    line = next(c for c in got["classes"] if c["class"] == "wrong_item")
    assert line["count"] == 3 and line["revision"] == {"rev-1": "3/4"}
    assert line["kappa"] == pytest.approx(tx.fleiss([[True] * 3, [False] * 3, [True, False, True]]))
    assert line["all_three_agree"] == pytest.approx(2 / 3)


def test_a_class_the_judges_do_not_agree_on_is_not_ranked() -> None:
    items = [{"id": "x", "classes": ["wrong_item", "incomplete"], "stale_cards": 0, "gender": "men", "budget": True, "revision": "r"}]
    got = tx.tabulate(items, {"wrong_item": (0.40, 0.8), "incomplete": (0.39, 0.8)})
    usable = {c["class"]: c["usable"] for c in got}
    assert usable["wrong_item"] and not usable["incomplete"]


def test_amounts_are_grouped_as_on_the_page() -> None:
    got = [jd.inr(n) for n in (900, 3000, 15000, 150000, 1234567.4)]
    assert got == ["900", "3,000", "15,000", "1,50,000", "12,34,567"]


def test_freshness_comes_from_the_files_of_a_refresh(tmp_path: Path) -> None:
    import gzip

    mf = _load("make_freshness")
    raw = tmp_path / "raw"
    raw.mkdir()
    stores = [{"slug": "libas", "sitemap_complete": True}, {"slug": "tjori", "sitemap_complete": False}]
    (tmp_path / "fetch.json").write_text(json.dumps({"stores": stores}), "utf-8")
    products = [
        {"id": 1, "title": "a", "variants": [{"available": True, "price": "9"}]},
        {"id": 2, "title": "b", "variants": [{"available": False, "price": "9"}]},
        {"id": 3, "title": "c", "variants": [{"price": "9"}]},
    ]
    (raw / "libas__sitemap.json.gz").write_bytes(gzip.compress(b'{"handles": {"a": "t", "b": "t"}}'))
    (raw / "libas__p0001.json.gz").write_bytes(gzip.compress(json.dumps({"products": products}).encode()))
    out = tmp_path / "f.json"
    assert mf.main(["--fetch-dir", str(tmp_path), "--out", str(out)]) == 0
    assert json.loads(out.read_text("utf-8")) == {"libas": {"listed": ["a", "b"], "sold_out": ["2"]}}
