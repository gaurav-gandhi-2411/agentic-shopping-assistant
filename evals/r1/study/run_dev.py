"""Send development queries of the R1 study to the live product. Rules: RUBRIC.md and ../README.md.

    python evals/r1/study/run_dev.py --work-dir DIR --account you@example.com [--limit 20] [--check]

Writes ``transcripts.jsonl`` in DIR, one line per query, and ``checks.json``: which model answered, from the live
logs. Continues where it stopped. DIR must be outside every repository. What was sent and why a day ended is also
kept in one ledger per user (``LEDGER``), so another DIR does not start the day again. ``--check`` sends nothing and only
checks the answers in DIR that have no check yet. Sends nothing when a rule cannot be checked. The held-out file
is never opened.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(HERE), str(REPO / "scripts" / "ops")]
import canary  # noqa: E402  - the live chat client that the daily canary uses
import common  # noqa: E402

DEV = HERE.parent / "dev_120.jsonl"
DEV_SHA256 = "0c26586695a554c7c186bce0ac6391aae9a8352b41597846223e03b6660c723b"
PROJECT, SERVICE = "stylemaitri-prod-260813", "asa-stylist-api"
MODEL = "openai/gpt-oss-20b"
LEDGER = Path.home() / ".asa-r1-study-ledger.jsonl"  # ids, times and stops; no message texts
MAX_PER_DAY = 20
MAX_TOKENS = 100_000
CLEAN_WINDOW = timedelta(minutes=15)
SPACING_S = 110.0  # 35 demo requests per hour and visitor, 8,000 tokens per minute
SESSION_QUERIES = 5  # a new demo session after so many
ANSWER_TIMEOUT_S = 90.0
LOG_LIMIT = 5000
CHECK_AFTER = timedelta(days=2)  # --check reads the logs so long after the last answer: a canary falls into it
LOG_SLACK = timedelta(seconds=60)  # an answer's log lines end by then; the next query is sent later (SPACING_S)
INTERRUPTED = "interrupted: the run was killed"
_429 = re.compile(r"(?<![\w-])(?<!\d[.,])429(?![\w-]|[.,]\d)")


class Stop(Exception):
    """A rule says: nothing more today."""


def dev_queries() -> list[dict[str, Any]]:
    """The 120 development queries in run order. Refuses a file that is not the pinned one."""
    raw = DEV.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DEV_SHA256:
        raise Stop("dev_120.jsonl is not the pinned file")
    rows = {r["id"]: r for r in map(json.loads, raw.decode("utf-8").splitlines())}
    order = sorted(rows)
    random.Random(42).shuffle(order)  # noqa: S311
    return [rows[i] for i in order]


def read_logs(since: datetime, account: str, until: datetime | None = None) -> list[dict[str, Any]]:
    """Model calls, 429s and model warnings of the live service since ``since``."""
    what = (
        f'resource.type="cloud_run_revision" AND resource.labels.service_name="{SERVICE}" '
        f'AND timestamp>="{since.isoformat()}" AND (jsonPayload.msg:"llm_call" OR jsonPayload.msg:"rerank" OR '
        'jsonPayload.msg:"429" OR jsonPayload.msg:"fallback" OR httpRequest.status=429)'
    )
    if until:
        what += f' AND timestamp<="{until.isoformat()}"'
    gcloud = shutil.which("gcloud")
    if gcloud is None:
        raise Stop("gcloud is not available")
    cmd = [gcloud, "logging", "read", what, f"--project={PROJECT}", f"--account={account}"]
    cmd += [f"--limit={LOG_LIMIT}", "--format=json"]
    try:
        done = subprocess.run(cmd, capture_output=True, timeout=120, check=True)  # noqa: S603
        rows = json.loads(done.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise Stop(f"live logs cannot be read ({type(exc).__name__})") from None
    if not isinstance(rows, list) or len(rows) >= LOG_LIMIT:
        raise Stop("live logs are not complete")
    return rows


def canary_or_stop(runs: list[dict[str, Any]], now: datetime) -> None:
    """The newest canary of this UTC day that sent its queries must have passed. A second run on a day is
    skipped by the canary's own limit and still ends as a success after a second."""
    day = now.date().isoformat()
    today = [
        r for r in runs
        if str(r["createdAt"])[:10] == day and not (r["conclusion"] == "success" and r["seconds"] < 60)
    ]  # fmt: skip
    if not today or max(today, key=lambda r: r["createdAt"])["conclusion"] != "success":
        raise Stop("today's canary has not passed")


def canary_runs() -> list[dict[str, Any]]:
    """The latest runs of the live canary, with how long each spent on its queries."""

    def gh(*args: str) -> Any:
        done = subprocess.run(  # noqa: S603
            ["gh", "run", *args], capture_output=True, timeout=60, check=True, cwd=REPO  # noqa: S607
        )
        return json.loads(done.stdout)

    try:
        runs = gh("list", "--workflow", "canary.yml", "--limit", "5", "--json", "databaseId,createdAt,conclusion")
        for r in runs:
            jobs = gh("view", str(r["databaseId"]), "--json", "jobs")["jobs"]
            step = next(s for j in jobs for s in j["steps"] if s["name"].startswith("Run canary"))
            began, ended = (datetime.fromisoformat(step[k]) for k in ("startedAt", "completedAt"))
            r["seconds"] = (ended - began).total_seconds()
        return runs
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, StopIteration) as exc:
        raise Stop(f"canary runs cannot be read ({type(exc).__name__})") from None


def model_call(row: dict[str, Any]) -> dict[str, Any] | None:
    """The model call that a log line reports, if it reports one."""
    try:
        call = json.loads(str(row.get("jsonPayload", {}).get("msg", "")))
    except ValueError:
        return None
    if not isinstance(call, dict):
        return None
    if call.get("event") == "rerank" and call.get("model"):  # the reranker writes its own line; no reply: no tokens
        return {**call, "input_tokens": call.get("prompt_tokens") or 0, "output_tokens": call.get("completion_tokens") or 0}
    return call if call.get("event") == "llm_call" else None


def trouble(row: dict[str, Any]) -> str:
    """Why this log line ends the day, or ""."""
    call = model_call(row)
    if call:
        return "" if call.get("model") == MODEL else f"a live request used {call.get('model')}"
    msg = str(row.get("jsonPayload", {}).get("msg", ""))
    if row.get("httpRequest", {}).get("status") == 429 or _429.search(msg) or "fallback" in msg:
        return f"429 or fallback in the live logs at {row.get('timestamp')}"
    return ""


def tokens_or_stop(rows: list[dict[str, Any]]) -> int:
    """Tokens of all live model calls in ``rows``. Raises Stop on another model, a fallback, a 429, no call at
    all (today's canary makes some, so such logs are not complete) and at the daily limit."""
    for r in rows:
        if why := trouble(r):
            raise Stop(why)
    calls = [c for r in rows if (c := model_call(r))]
    if not calls:
        raise Stop("no model call in the live logs, not even the canary's")
    try:
        total = sum(int(c["input_tokens"]) + int(c["output_tokens"]) for c in calls)
    except (KeyError, TypeError, ValueError):
        raise Stop("a model call without a token count in the live logs") from None
    if total >= MAX_TOKENS:
        raise Stop(f"{total} tokens used today")
    return total


def check_rows(work: Path, logs: list[dict[str, Any]], day: str = "") -> dict[str, dict[str, Any]]:
    """Mark which answers another model gave, or that met a 429, from the log lines written while each was made.
    Other visitors' calls in those seconds count too. Returns the checks of the rows of ``day`` (all unchecked rows
    without one) and saves them. An answer without any line is either a fixed text that no model wrote, or its lines
    are missing: it stays unchecked until the logs show a later model call."""
    checks, new = common.read_checks(work), {}
    calls = sorted(
        (datetime.fromisoformat(x["timestamp"]), x.get("resource", {}).get("labels", {}).get("revision_name"))
        for x in logs
        if model_call(x) is not None
    )
    for r in common.read_lines(work / "transcripts.jsonl"):
        if (r["at"][:10] != day) if day else (r["id"] in checks):
            continue
        began = datetime.fromisoformat(r["at"])
        ended = began + timedelta(milliseconds=r["latency_ms"]) + LOG_SLACK
        seen = [x for x in logs if began <= datetime.fromisoformat(x["timestamp"]) <= ended]
        why = next((w for x in seen if (w := trouble(x))), "")
        if (r.get("error") or "").startswith(INTERRUPTED):
            why = INTERRUPTED  # our failure, not the product's
        labels = [x.get("resource", {}).get("labels", {}) for x in seen]
        revision = next((b["revision_name"] for b in labels if b.get("revision_name")), None)
        later = [rev for at, rev in calls if at > ended]
        if not seen and later:  # the revision before and after it, when they are the same
            earlier = [rev for at, rev in calls if at < began]
            revision = later[0] if earlier and earlier[-1] == later[0] else None
        new[r["id"]] = {
            "clean": not why,
            "why": why,
            "calls": sum(model_call(x) is not None for x in seen),
            "revision": revision or "unknown",
            "proven": bool(seen or later),
        }
    checks.update({i: c for i, c in new.items() if c["proven"]})
    (work / "checks.json").write_text(json.dumps(checks, indent=1), encoding="utf-8")
    return new


def is_429(exc: canary.CanaryError) -> bool:
    """Whether the live product refused with HTTP 429 (the handshake says so only in its text)."""
    return exc.http_status == 429 or bool(_429.search(str(exc)))


def ask(base: str, token: str, query: str) -> dict[str, Any]:
    """One message in a new conversation. Never raises for a failed answer: it is a result."""
    out: dict[str, Any] = {"answer": "", "items": None, "final_state": None, "error": None}
    text: list[str] = []
    sock = None
    started = time.perf_counter()
    try:
        auth = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}
        ticket = canary.http_post_json(f"{base}/auth/ws-ticket", auth)["ticket"]
        url = f"{base.replace('http', 'ws', 1)}/chat/stream?" + urllib.parse.urlencode(
            {"ticket": ticket}
        )
        sock = canary.ws_connect(url, ANSWER_TIMEOUT_S)
        started = time.perf_counter()
        msg = {"type": "user_message", "conversation_id": None, "message": query}
        canary.ws_send_text(sock, json.dumps(msg))
        while True:
            frame = json.loads(canary.ws_recv_text(sock, started + ANSWER_TIMEOUT_S))
            kind = frame.get("type")
            if kind == "items":
                out["items"] = frame.get("items")
            elif kind == "token":
                text.append(str(frame.get("text", "")))
            elif kind == "done":
                out["final_state"] = frame.get("final_state")
                break
            elif kind in ("error", "cancelled"):
                out["error"] = f"{kind}: {frame.get('code') or frame.get('message')}"
                out["capped"] = frame.get("code") in canary.CAP_CODES
                break
    except Exception as exc:  # noqa: BLE001 - whatever went wrong, the shopper got no answer
        out["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        out["capped"] = isinstance(exc, canary.CanaryError) and is_429(exc)
    finally:
        out["latency_ms"] = round((time.perf_counter() - started) * 1000)
        if sock is not None:
            sock.close()
    out["answer"] = "".join(text)
    out["cards"] = canary.collect_cards(out["items"], out["final_state"] or {})
    return out


def keep_interrupted(work: Path, ledger: Path) -> None:
    """A run was killed while it waited for an answer: the query was sent, so it is kept as one without an answer."""
    note = work / "sending.json"
    if not note.exists():
        return
    q = json.loads(note.read_text("utf-8"))
    book = common.read_lines(ledger)
    sent = any(e.get("id") == q["id"] and e["at"] == q["at"] for e in book)
    known = {r["id"] for r in common.read_lines(work / "transcripts.jsonl")} | {e.get("refused") for e in book}
    if sent and q["id"] not in known:
        lost = {"answer": "", "items": None, "final_state": None, "error": INTERRUPTED, "cards": []}
        common.append(work / "transcripts.jsonl", {**q, **lost, "latency_ms": round(ANSWER_TIMEOUT_S * 1000)})
    note.unlink()


def sent_or_stop(ledger: Path, done: list[dict[str, Any]], day: str) -> int:
    """How many queries were sent on ``day``. Raises Stop when that day has ended, or when ``done`` lacks an answer."""
    book = common.read_lines(ledger)
    known = {e["id"] for e in book if "id" in e}
    for r in done:  # answers from before the ledger existed
        if r["id"] not in known:
            common.append(ledger, {"id": r["id"], "at": r["at"]})
    book = common.read_lines(ledger)
    if why := next((e["stop"] for e in book if e.get("day") == day), None):
        raise Stop(f"this day has ended already: {why}")
    refused = {e["refused"] for e in book if "refused" in e}
    lost = {e["id"] for e in book if "id" in e} - refused - {r["id"] for r in done}
    if lost:
        raise Stop(f"already sent, but not in this folder: {', '.join(sorted(lost))}")
    return sum("id" in e and e["at"][:10] == day for e in book)


def run(
    work: Path,
    ledger: Path,
    limit: int,
    logs: Callable[[datetime], list[dict[str, Any]]],
    asker: Callable[[str, str], dict[str, Any]],
    session: Callable[[], str],
    canaries: Callable[[], list[dict[str, Any]]],
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Send up to ``limit`` queries. Returns why it ended."""
    out, start = work / "transcripts.jsonl", now()
    day = start.date().isoformat()
    since = min(start.replace(hour=0, minute=0, second=0, microsecond=0), start - CLEAN_WINDOW)
    keep_interrupted(work, ledger)
    done = common.read_lines(out)
    seen = {r["id"] for r in done}
    token, sent, used = "", 0, 0
    try:
        left = MAX_PER_DAY - sent_or_stop(ledger, done, day)
        todo = [q for q in dev_queries() if q["id"] not in seen][: max(min(limit, left), 0)]
        canary_or_stop(canaries(), start)
        used = tokens_or_stop(logs(since))
        for i, q in enumerate(todo):
            if i % SESSION_QUERIES == 0:
                token = session()
            at = now().isoformat()
            asked = {"id": q["id"], "at": at, "query": q["query"]}
            (work / "sending.json").write_text(json.dumps(asked, ensure_ascii=False), encoding="utf-8")
            common.append(ledger, {"id": q["id"], "at": at})
            sent += 1
            res = asker(token, q["query"])
            if res.pop("capped", False):
                common.append(ledger, {"refused": q["id"]})
                raise Stop("the demo limit was reached")  # says nothing about the query: asked again another day
            common.append(out, {**asked, **res})
            print(i + 1, q["id"], len(res["cards"]), "cards", res["latency_ms"], "ms", res["error"] or "", flush=True)
            sleep(SPACING_S)  # also after the last one: its log lines have to arrive
            rows = logs(since)
            checks = check_rows(work, rows, day)
            used = tokens_or_stop(rows)
            if len(checks) >= 2 and not any(c["calls"] for c in checks.values()):
                raise Stop("no model call in the live logs for any answer of today")
            if now().date() != start.date():
                raise Stop("a new UTC day began: its canary comes first")
    except (Stop, canary.CanaryError) as exc:
        if sent or (isinstance(exc, canary.CanaryError) and is_429(exc)):
            common.append(ledger, {"day": day, "stop": str(exc)})
        return f"stopped: {exc}"
    return f"finished {sent} queries, {used} tokens today by all live traffic"


def main(argv: list[str] | None = None) -> int:
    """CLI entry. 0 = the planned queries were sent, 1 = stopped by a rule."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work-dir", required=True, type=Path)
    ap.add_argument("--account", required=True, help="Google account that may read the live logs")
    ap.add_argument("--limit", type=int, default=MAX_PER_DAY)
    ap.add_argument("--check", action="store_true", help="only check the unchecked answers in the folder")
    a = ap.parse_args(argv)
    work = common.work_dir(a.work_dir)
    if a.check:
        checks = common.read_checks(work)
        rows = common.read_lines(work / "transcripts.jsonl")
        times = [datetime.fromisoformat(r["at"]) for r in rows if r["id"] not in checks]
        if times:
            try:
                logs = read_logs(min(times) - CLEAN_WINDOW, a.account, max(times) + CHECK_AFTER)
            except Stop as exc:
                print(f"nothing checked: {exc}")
                return 1
            for i, c in check_rows(work, logs).items():
                says = "ok" if c["clean"] else f"left out: {c['why']}"
                says = says if c["proven"] else "still unchecked: no later model call in the live logs yet"
                print(i, says, c["calls"], "calls", c["revision"])
        return 0
    base = canary.DEFAULT_BASE_URL
    end = run(
        work,
        LEDGER,
        a.limit,
        lambda since: read_logs(since, a.account),
        lambda token, query: ask(base, token, query),
        lambda: canary.http_post_json(f"{base}/demo/session", timeout=canary.SESSION_TIMEOUT_S)["session_token"],
        canary_runs,
    )
    print(end)
    return 0 if end.startswith("finished") else 1


if __name__ == "__main__":
    sys.exit(main())
