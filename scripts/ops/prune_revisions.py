"""List the Cloud Run revisions that can go, and print one delete command for each. Deletes nothing itself.

    gcloud run services describe asa-stylist-api --region R --project P --account=A --format=json > service.json
    gcloud run revisions list --service asa-stylist-api --region R --project P --account=A --format=json > revs.json
    python scripts/ops/prune_revisions.py --service-json service.json --revisions-json revs.json \
        --keep 5 --region R --project P --account A

No workflow deletes a revision (DEPLOY.md): GG reads the printed commands and runs them by hand. Always kept: every
revision named in the service's traffic (serving or tagged), the newest one, and the ``--keep`` newest others.
Anything unreadable, or a serving revision missing from the listing, is refused (exit 2).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

_NAME = re.compile(r"[a-z][a-z0-9-]{0,62}")


class PruneError(Exception):
    """The input does not allow a safe choice."""


def removable(service: dict[str, Any], revisions: list[dict[str, Any]], keep: int) -> list[str]:
    """Names of the revisions that may be deleted, oldest first."""
    if keep < 2:
        raise PruneError("keep at least 2: the serving revision and one to roll back to")
    try:
        traffic = service["status"]["traffic"]
        serving = {t["revisionName"] for t in traffic if t.get("percent")}
        named = {t["revisionName"] for t in traffic if t.get("revisionName")}
        named |= {service["status"]["latestReadyRevisionName"], service["status"]["latestCreatedRevisionName"]}
        found = {r["metadata"]["name"]: r["metadata"]["creationTimestamp"] for r in revisions}
    except (KeyError, TypeError) as exc:
        raise PruneError(f"unreadable input: {exc}") from exc
    if not serving:
        raise PruneError("no revision serves traffic: nothing is safe to delete")
    if lost := named - set(found):
        raise PruneError(f"the listing is incomplete, it lacks {', '.join(sorted(lost))}")
    if bad := [n for n in found if not _NAME.fullmatch(n)]:
        raise PruneError(f"unexpected revision name {bad[0]!r}")
    newest = sorted(found, key=lambda n: found[n], reverse=True)
    kept = named | set(newest[:keep])
    return [n for n in reversed(newest) if n not in kept]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--service-json", type=Path, required=True)
    ap.add_argument("--revisions-json", type=Path, required=True)
    ap.add_argument("--keep", type=int, default=5)
    for name in ("--region", "--project", "--account"):
        ap.add_argument(name, required=True)
    a = ap.parse_args(argv)
    try:
        service = json.loads(a.service_json.read_text(encoding="utf-8"))
        revisions = json.loads(a.revisions_json.read_text(encoding="utf-8"))
        gone = removable(service, revisions, a.keep)
    except (PruneError, OSError, ValueError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    print(f"# {len(revisions)} revisions, {len(gone)} can go. Nothing has been deleted.")
    for name in gone:
        print(
            f"gcloud run revisions delete {name} --region={a.region} --project={a.project} --account={a.account} --quiet"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
