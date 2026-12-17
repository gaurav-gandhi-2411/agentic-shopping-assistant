"""Alert when the Cloud Run service accumulates too many revisions (read-only; needs ``issues: write``).

    gcloud run revisions list --service S --region R --project P --format=json > revisions.json
    python scripts/ops/revision_alert.py --repo OWNER/REPO --run-url URL --revisions-json revisions.json

Nothing here deletes a revision: removing old revisions is a manual decision (see
``docs/ops/catalogue-refresh-integration.md``). Above ``REVISION_ALERT_THRESHOLD`` the run opens or
updates ONE ``prod-alert`` issue (the lifecycle and gh wrapper are ``refresh_alert.apply``, itself the
canary's); at or below it an open issue of this title is closed.

Fails CLOSED on its own errors: an unreadable, non-list or empty listing exits 2 and touches no
issue, so a broken ``gcloud`` call can never read as "0 revisions". It runs as a job AFTER the deploy
and cannot undo or block a deploy that already finished.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import canary  # noqa: E402
import refresh_alert  # noqa: E402

# Cloud Run's per-service revision cap is 1000; alert at half so there is time to clean up by hand.
REVISION_ALERT_THRESHOLD = 500
ALERT_TITLE = "Cloud Run revision count is high (asa-stylist-api)"


class RevisionCountError(Exception):
    """The revision listing is unreadable or implausible (fail closed)."""


def count_revisions(list_output: str) -> int:
    """Number of revisions in ``gcloud run revisions list --format=json`` output.

    Raises:
        RevisionCountError: not JSON, not a list of objects, or empty. A service that was just
            deployed has at least one revision, so an empty list means the call went wrong.
    """
    try:
        data = json.loads(list_output)
    except ValueError as exc:
        raise RevisionCountError("revision listing is not valid JSON") from exc
    if not isinstance(data, list) or not all(isinstance(r, dict) for r in data):
        raise RevisionCountError("revision listing is not a JSON list of objects")
    if not data:
        raise RevisionCountError("revision listing is empty; refusing to read it as 0 revisions")
    return len(data)


def over_threshold(count: int, threshold: int = REVISION_ALERT_THRESHOLD) -> bool:
    """True when ``count`` strictly exceeds ``threshold`` (500 does not alert, 501 does)."""
    return count > threshold


def build_body(count: int, run_url: str, heading: str) -> str:
    """Issue body: numbers only, no listing content."""
    return (
        f"{heading}: the service has {count} Cloud Run revisions "
        f"(alert above {REVISION_ALERT_THRESHOLD}; Cloud Run's cap is 1000).\n\n"
        "No automated revision deletion exists. Deleting old revisions is a manual step: keep the "
        "serving revision, every tagged revision and the rollback target.\n\n"
        f"[Workflow run]({run_url})"
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: 0 ok, 2 the listing could not be read, 1 the issue could not be updated."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--run-url", required=True)
    ap.add_argument("--revisions-json", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        count = count_revisions(args.revisions_json.read_text(encoding="utf-8"))
    except (OSError, RevisionCountError) as exc:
        print(f"::error::cannot count revisions: {exc}", file=sys.stderr)
        return 2
    alert = over_threshold(count)
    body = build_body(count, args.run_url, "## Too many revisions\n\nDetected" if alert else "Now")
    try:
        action = refresh_alert.apply(
            args.repo,
            "failure" if alert else "success",
            {},
            args.run_url,
            title=ALERT_TITLE,
            body=body,
            recovered=f"the service is back to {count} revisions",
        )
    except canary.CanaryError as exc:
        print(f"::error::could not update the alert issue: {exc}", file=sys.stderr)
        return 1
    print(f"revisions: {count} (threshold {REVISION_ALERT_THRESHOLD}); issue action: {action.kind}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
