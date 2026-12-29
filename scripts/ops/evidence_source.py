"""Which artifact holds the newest drop evidence? (docs/ops/first-gated-rollout.md, sections 5.1 and 5.4)

A sample's result stands until it expires, so every run continues the newest evidence. Nobody chooses it: a run
that started without it could sample a store again until the sample passes. Only runs of this workflow on master
count, started by hand or by its schedule. Prints the artifact id, or nothing when no run has any evidence.
Exit 1 when that cannot be determined.

    python scripts/ops/evidence_source.py
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_spacing import RUN_LIMIT, WORKFLOW, gh_json  # noqa: E402

ARTIFACT = "catalogue-refresh-evidence"
EVENTS = frozenset({"workflow_dispatch", "schedule"})  # never pull_request: a fork can name its branch master


def newest(read: Callable[..., Any] = gh_json) -> int | None:
    """Id of the newest usable evidence artifact, or None."""
    listing = ["run", "list", "--workflow", WORKFLOW, "--branch", "master", "--limit", str(RUN_LIMIT)]
    runs = read(*listing, "--json", "databaseId,event,headBranch")
    mine = [r["databaseId"] for r in runs if r["event"] in EVENTS and r["headBranch"] == "master"]
    for run in sorted(mine, reverse=True):
        found = read("api", f"repos/{{owner}}/{{repo}}/actions/runs/{run}/artifacts?name={ARTIFACT}")
        usable = [a for a in found["artifacts"] if a["name"] == ARTIFACT and not a["expired"]]
        if usable:
            return int(max(usable, key=lambda a: a["created_at"])["id"])
    if len(runs) >= RUN_LIMIT:
        raise ValueError("too many runs to say that there is no evidence")
    return None


def main() -> int:
    """CLI entry."""
    try:
        got = newest()
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
        print(f"::error::earlier evidence could not be looked up ({type(exc).__name__})", file=sys.stderr)
        return 1
    print("" if got is None else got)
    return 0


if __name__ == "__main__":
    sys.exit(main())
