"""Deploy gate for the DISABLE_API_DOCS switch (rules: docs/ops/api-docs-switch.md).

Stdlib only; fails CLOSED (an unreachable URL is a failure, never a pass).

  api_docs_switch.py routes --base-url URL
      /openapi.json, /docs, /redoc must be 404 and /ping, /readyz 200 on URL.

The config-parity half of this switch (DISABLE_API_DOCS allowlisted in the env diff and required to
be the literal "true" on the new revision) lives in scripts/ops/check_parity.py, together with the
INDEX_BUILD_ID pin assertions of the index rollout (catalogue refresh integration).
"""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from collections.abc import Callable

HIDDEN_PATHS = ("/openapi.json", "/docs", "/redoc")
LIVE_PATHS = ("/ping", "/readyz")
FETCH_TIMEOUT_S = 150  # tag URL is already warm after the smoke test; headroom for a cold one


class GateFailure(Exception):
    """Raised for any violation or unverifiable input; the message names the offender."""


Fetcher = Callable[[str], int]


def fetch_status(url: str) -> int:
    """GET url and return the HTTP status; 0 when unreachable. Public URLs only, no secrets."""
    req = urllib.request.Request(url, headers={"User-Agent": "asa-docs-switch/1"})  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=FETCH_TIMEOUT_S) as resp:  # noqa: S310
            return int(resp.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)
    except (urllib.error.URLError, TimeoutError, OSError):
        return 0


def check_routes(base_url: str, fetch: Fetcher = fetch_status) -> None:
    """Raise GateFailure unless docs routes are 404 and live routes are 200."""
    base = base_url.rstrip("/")
    bad = []
    for path in HIDDEN_PATHS:
        got = fetch(base + path)
        if got != 404:
            bad.append(f"{path} -> {got}, expected 404")
    for path in LIVE_PATHS:
        got = fetch(base + path)
        if got != 200:
            bad.append(f"{path} -> {got}, expected 200")
    if bad:
        raise GateFailure("; ".join(bad))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("routes")
    r.add_argument("--base-url", required=True)
    args = ap.parse_args(argv)
    try:
        check_routes(args.base_url)
        print(f"docs hidden OK: {HIDDEN_PATHS} -> 404; {LIVE_PATHS} -> 200")
    except GateFailure as exc:
        print(f"FAIL  {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
