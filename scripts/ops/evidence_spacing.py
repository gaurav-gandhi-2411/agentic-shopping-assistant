"""May an evidence-only refresh run start now? (docs/ops/first-gated-rollout.md, section 5.4 point 7)

At most two such runs start per UTC day, and one starts at least 8 hours after the last one ended. Earlier
runs are found by their title. A run that is started again ("Re-run jobs") keeps its id and would hide its first
attempt, so only a first attempt may start. A run that never reached its fetch (refused here, or a failed set-up)
sent nothing to a store and does not count. Anything that cannot be read is a refusal.

    python scripts/ops/evidence_spacing.py --this-run "$GITHUB_RUN_ID" --attempt "$GITHUB_RUN_ATTEMPT"     # exit 0 = may start, 1 = refused
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any

WORKFLOW = "catalogue-refresh.yml"
TITLE = "Catalogue refresh: evidence only"  # the workflow's run-name
FETCH_STEP = "Fetch ("  # start of the name of the step that contacts the stores
MAX_PER_DAY = 2
MIN_PAUSE = timedelta(hours=8)
RUN_LIMIT = 100


def gh_json(*args: str) -> Any:
    """Output of a read-only ``gh`` command. Raises when it fails."""
    cmd = ["gh", *args]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=True)  # noqa: S603
    return json.loads(done.stdout)


def contacted_stores(run_id: int, read: Callable[..., Any]) -> bool:
    """Whether the run's fetch step started."""
    steps = [s for j in read("run", "view", str(run_id), "--json", "jobs")["jobs"] for s in j["steps"]]
    fetch = [s for s in steps if s["name"].startswith(FETCH_STEP)]
    return any(s["conclusion"] != "skipped" for s in fetch)


def refusal(this_run: int, now: datetime, read: Callable[..., Any] = gh_json) -> str:
    """Why the run may not start, or "" when it may."""
    fields = "databaseId,displayTitle,status,startedAt,updatedAt"
    runs = read("run", "list", "--workflow", WORKFLOW, "--limit", str(RUN_LIMIT), "--json", fields)
    if all(r["databaseId"] != this_run for r in runs):
        return "the list of runs does not contain this run: it cannot be trusted"
    today = 0
    for r in runs:
        if r["displayTitle"] != TITLE or r["databaseId"] == this_run:
            continue
        if r["status"] != "completed":
            return f"evidence-only run {r['databaseId']} is not finished"
        started, ended = (datetime.fromisoformat(r[k]) for k in ("startedAt", "updatedAt"))
        recent = now - ended < MIN_PAUSE
        if not (recent or started.date() == now.date()) or not contacted_stores(r["databaseId"], read):
            continue
        if recent:
            return f"evidence-only run {r['databaseId']} ended at {ended:%H:%M} UTC: wait 8 hours"
        today += 1
    if today >= MAX_PER_DAY:
        return f"{today} evidence-only runs already started today (UTC)"
    return ""


def main(argv: list[str] | None = None) -> int:
    """CLI entry."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--this-run", required=True, type=int)
    ap.add_argument("--attempt", required=True, type=int)
    a = ap.parse_args(argv)
    try:
        why = refusal(a.this_run, datetime.now(timezone.utc))
        if a.attempt != 1:
            why = "it was started again: start a new run instead"
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
        why = f"the earlier runs could not be read ({type(exc).__name__})"
    print(f"::error::evidence-only run refused: {why}" if why else "evidence-only run may start")
    return 1 if why else 0


if __name__ == "__main__":
    sys.exit(main())
