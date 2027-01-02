"""What our workflows may download from the index bucket: nothing (docs/ops/ci-index-cost.md).

    python scripts/ci/egress.py plan --need BYTES     refuse (exit 1) any download, and a month that had one

Google bills every byte that leaves the bucket for a GitHub runner, so the limit is 0. No workflow has a download
step; tests/test_no_bucket_downloads.py keeps it so. This is the second lock: whoever adds one must record it
first, as an artifact named ``bucket-egress-<bytes>-<run>-<attempt>-<job>``, and any record makes every working
eval of that month fail.

An unreadable ledger is a refusal: unknown spending is not zero spending.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

LIMIT = 0  # bytes a month; do not raise it
PRICE_PER_GIB = 0.12  # USD, list price for the internet outside Asia and Australia (read 2026-12-31)
PREFIX = "bucket-egress-"
_NAME = re.compile(r"bucket-egress-(\d+)-\d+-\d+-[a-z]+")
_MAX_PAGES = 100

Page = Callable[[int], list[dict[str, Any]]]


class LedgerError(Exception):
    """The month's total cannot be known."""


def github_page(number: int) -> list[dict[str, Any]]:
    """One page of the repository's artifacts, newest first."""
    path = f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/artifacts?per_page=100&page={number}"
    done = subprocess.run(["gh", "api", path], capture_output=True, text=True, check=False)  # noqa: S603, S607
    if done.returncode:
        raise LedgerError(f"cannot list the artifacts: {done.stderr.strip()[:200]}")
    try:
        found: list[dict[str, Any]] = json.loads(done.stdout)["artifacts"]
    except (ValueError, KeyError) as exc:
        raise LedgerError("unreadable list of artifacts") from exc
    return found


def month_total(page: Page, month: str) -> int:
    """Bytes recorded in ``month`` (``YYYY-MM``, UTC). Artifacts come newest first."""
    total = 0
    for number in range(1, _MAX_PAGES + 1):
        rows = page(number)
        for row in rows:
            if row["created_at"][:7] < month:
                return total
            if row["name"].startswith(PREFIX) and row["created_at"][:7] == month:
                match = _NAME.fullmatch(row["name"])
                if not match:
                    raise LedgerError(f"unreadable record {row['name']!r}")
                total += int(match[1])
        if not rows:
            return total
    raise LedgerError(f"more than {_MAX_PAGES} pages of artifacts this month")


def within(so_far: int, need: int) -> bool:
    """Whether ``need`` more bytes stay inside the month's limit."""
    return so_far + need <= LIMIT


def _say(text: str) -> None:
    print(text)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(summary).open("a", encoding="utf-8") as f:
            f.write(text + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("plan").add_argument("--need", type=int, required=True)
    a = ap.parse_args(argv)
    month = datetime.now(UTC).strftime("%Y-%m")
    try:
        so_far = month_total(github_page, month)
    except (LedgerError, KeyError) as exc:
        print(f"::error title=Bucket downloads unknown::{exc}. Nothing may be downloaded.")
        return 1
    _say(
        f"Bucket downloads recorded in {month}: {so_far:,} bytes (about ${so_far / 1024**3 * PRICE_PER_GIB:.2f}); "
        f"asked for now: {a.need:,}; limit: {LIMIT}"
    )
    if within(so_far, a.need):
        return 0
    print(
        "::error title=No bucket downloads on runners::"
        f"{so_far + a.need:,} bytes in {month}, allowed: {LIMIT}. "
        "Find the workflow that reads the bucket (docs/ops/ci-index-cost.md); do not raise the limit."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
