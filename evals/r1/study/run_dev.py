"""Send development queries of the R1 study to the live product. Rules: RUBRIC.md and ../README.md.

    python evals/r1/study/run_dev.py --work-dir DIR --account you@example.com [--limit 40]

Writes ``transcripts.jsonl`` in DIR, one line per query, and continues where it stopped. DIR must be outside
the repository. Sends nothing when a rule cannot be checked. The held-out file is never opened.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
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
sys.path.insert(0, str(REPO / "scripts" / "ops"))
import canary  # noqa: E402  - the live chat client that the daily canary uses

DEV = HERE.parent / "dev_120.jsonl"
DEV_SHA256 = "0c26586695a554c7c186bce0ac6391aae9a8352b41597846223e03b6660c723b"
PROJECT, SERVICE = "stylemaitri-prod-260813", "asa-stylist-api"
MODEL = "openai/gpt-oss-20b"
MAX_PER_DAY = 40
MAX_TOKENS = 100_000
CLEAN_WINDOW = timedelta(minutes=15)
SPACING_S = 110.0  # 35 demo requests per hour and visitor, 8,000 tokens per minute
SESSION_QUERIES = 5  # a new demo session after so many
ANSWER_TIMEOUT_S = 90.0
LOG_LIMIT = 5000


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


def read_logs(since: datetime, account: str) -> list[dict[str, Any]]:
    """Model calls, 429s and model warnings of the live service since ``since``."""
    what = (
        f'resource.type="cloud_run_revision" AND resource.labels.service_name="{SERVICE}" '
        f'AND timestamp>="{since.isoformat()}" AND (jsonPayload.msg:"llm_call" OR '
        'jsonPayload.msg:"429" OR jsonPayload.msg:"fallback" OR httpRequest.status=429)'
    )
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


def tokens_or_stop(rows: list[dict[str, Any]]) -> int:
    """Tokens of the gpt-oss-20b calls in ``rows``. Raises Stop on another model, a fallback or a 429."""
    total = 0
    for r in rows:
        msg = str(r.get("jsonPayload", {}).get("msg", ""))
        try:
            call = json.loads(msg)
        except ValueError:
            call = {}
        if isinstance(call, dict) and call.get("event") == "llm_call":
            if call.get("model") != MODEL:
                raise Stop(f"a live request used {call.get('model')}")
            total += int(call["input_tokens"]) + int(call["output_tokens"])
        elif r.get("httpRequest", {}).get("status") == 429 or "429" in msg or "fallback" in msg:
            raise Stop(f"429 or fallback in the live logs at {r.get('timestamp')}")
    return total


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
    finally:
        out["latency_ms"] = round((time.perf_counter() - started) * 1000)
        if sock is not None:
            sock.close()
    out["answer"] = "".join(text)
    out["cards"] = canary.collect_cards(out["items"], out["final_state"] or {})
    return out


def run(
    out: Path,
    limit: int,
    logs: Callable[[datetime], list[dict[str, Any]]],
    asker: Callable[[str, str], dict[str, Any]],
    session: Callable[[], str],
    canaries: Callable[[], list[dict[str, Any]]],
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Send up to ``limit`` queries. Returns why it ended."""
    done = [json.loads(x) for x in out.read_text("utf-8").splitlines()] if out.exists() else []
    seen = {r["id"] for r in done}
    today = sum(r["at"][:10] == now().date().isoformat() for r in done)
    todo = [q for q in dev_queries() if q["id"] not in seen][: max(min(limit, MAX_PER_DAY - today), 0)]
    start = now()
    token = ""
    try:
        canary_or_stop(canaries(), start)
        tokens_or_stop(logs(start - CLEAN_WINDOW))
        for i, q in enumerate(todo):
            if i:
                sleep(SPACING_S)
                if now().date() != start.date():
                    raise Stop("a new UTC day began: its canary comes first")
                used = tokens_or_stop(logs(start))
                if used >= MAX_TOKENS:
                    raise Stop(f"{used} tokens used")
            if i % SESSION_QUERIES == 0:
                token = session()
            at = now().isoformat()
            res = asker(token, q["query"])
            if res.pop("capped", False):
                raise Stop("the demo limit was reached")  # says nothing about the query: not recorded
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"id": q["id"], "at": at, "query": q["query"], **res}, ensure_ascii=False) + "\n")
            print(i + 1, q["id"], len(res["cards"]), "cards", res["latency_ms"], "ms", res["error"] or "", flush=True)
        used = tokens_or_stop(logs(start))
    except (Stop, canary.CanaryError) as exc:
        return f"stopped: {exc}"
    return f"finished {len(todo)} queries, {used} tokens"


def main(argv: list[str] | None = None) -> int:
    """CLI entry. 0 = the planned queries were sent, 1 = stopped by a rule."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work-dir", required=True, type=Path)
    ap.add_argument("--account", required=True, help="Google account that may read the live logs")
    ap.add_argument("--limit", type=int, default=MAX_PER_DAY)
    a = ap.parse_args(argv)
    work = a.work_dir.resolve()
    if work.is_relative_to(REPO):
        ap.error("--work-dir must be outside the repository: transcripts are not committed")
    work.mkdir(parents=True, exist_ok=True)
    base = canary.DEFAULT_BASE_URL
    end = run(
        work / "transcripts.jsonl",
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
