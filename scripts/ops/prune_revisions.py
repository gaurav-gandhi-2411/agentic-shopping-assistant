"""List the Cloud Run revisions that can go, and print one delete command for each. Deletes nothing itself.

    gcloud run services describe asa-stylist-api --region R --project P --account=A --format=json > service.json
    gcloud run revisions list --service asa-stylist-api --region R --project P --account=A --format=json > revs.json
    python scripts/ops/prune_revisions.py --service-json service.json --revisions-json revs.json \
        --rollback REVISION --keep 5 --region R --project P --account A

No workflow deletes a revision (DEPLOY.md): GG reads the printed commands and runs them by hand. Always kept: every
revision named in the service's traffic (serving or tagged), the one named with ``--rollback``, and besides those the
``--keep`` newest. The rollback revision must be named, because the listing cannot tell a revision that once served
from a newer one whose deploy failed. Anything unreadable, incomplete or of another service is refused (exit 2).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

_NAME = re.compile(r"[a-z][a-z0-9-]{0,62}")
_TIME = re.compile(r"\d{4}-\d\d-\d\dT")


class PruneError(Exception):
    """The input does not allow a safe choice."""


def removable(service: dict[str, Any], revisions: list[dict[str, Any]], rollback: str, keep: int) -> list[str]:
    """Names of the revisions that may be deleted, oldest first."""
    if keep < 0:
        raise PruneError("--keep must not be negative")
    try:
        owner = service["metadata"]["name"]
        traffic = service["status"]["traffic"]
        serving = {t["revisionName"] for t in traffic if t.get("percent")}
        named = {t["revisionName"] for t in traffic if t.get("revisionName")}
        named |= {service["status"]["latestReadyRevisionName"], service["status"]["latestCreatedRevisionName"]}
        found = {r["metadata"]["name"]: str(r["metadata"]["creationTimestamp"]) for r in revisions}
        foreign = [r for r in revisions if r["metadata"]["labels"]["serving.knative.dev/service"] != owner]
    except (KeyError, TypeError, AttributeError) as exc:
        raise PruneError(f"unreadable input: {exc}") from exc
    if not serving:
        raise PruneError("no revision serves traffic: nothing is safe to delete")
    if foreign:
        raise PruneError(f"the listing holds revisions of another service than {owner}")
    if bad := [n for n, created in found.items() if not _NAME.fullmatch(n) or not _TIME.match(created)]:
        raise PruneError(f"unexpected name or date of revision {bad[0]!r}")
    if rollback in serving:
        raise PruneError(f"{rollback} is serving: name the revision to roll back to")
    named.add(rollback)
    if lost := named - set(found):
        raise PruneError(f"the listing is incomplete, it lacks {', '.join(sorted(lost))}")
    others = sorted(set(found) - named, key=lambda n: found[n], reverse=True)
    return others[keep:][::-1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--service-json", type=Path, required=True)
    ap.add_argument("--revisions-json", type=Path, required=True)
    ap.add_argument("--rollback", required=True, help="the revision that served before the current one")
    ap.add_argument("--keep", type=int, default=5)
    for name in ("--region", "--project", "--account"):
        ap.add_argument(name, required=True)
    a = ap.parse_args(argv)
    try:
        service = json.loads(a.service_json.read_bytes())  # bytes: PowerShell 5.1 writes UTF-16
        revisions = json.loads(a.revisions_json.read_bytes())
        gone = removable(service, revisions, a.rollback, a.keep)
    except (PruneError, OSError, ValueError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    print(f"# {len(revisions)} revisions, {len(gone)} can go. Nothing has been deleted yet; a deleted revision cannot be restored. Each delete asks before it runs.")
    for name in gone:
        print(
            f"gcloud run revisions delete {name} --region={a.region} --project={a.project} --account={a.account}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
