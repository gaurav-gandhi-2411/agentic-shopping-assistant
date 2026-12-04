"""Deploy gates for the DISABLE_API_DOCS switch (rules: docs/ops/api-docs-switch.md).

Stdlib only; fails CLOSED (unreadable or malformed input is a failure, never a pass).

  api_docs_switch.py parity PREV.json NEW.json
      Config parity between the serving revision and the new one (env, limits, concurrency,
      timeout, service account, maxScale), where the env diff excludes EXACTLY the name
      DISABLE_API_DOCS, and the new revision must carry DISABLE_API_DOCS as the literal "true".
  api_docs_switch.py routes --base-url URL
      /openapi.json, /docs, /redoc must be 404 and /ping, /readyz 200 on URL.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

FLAG = "DISABLE_API_DOCS"
# The one env name allowed to differ between serving and new revision (deliberate, single hole).
PARITY_ALLOWLIST = frozenset({FLAG})
HIDDEN_PATHS = ("/openapi.json", "/docs", "/redoc")
LIVE_PATHS = ("/ping", "/readyz")
FETCH_TIMEOUT_S = 150  # tag URL is already warm after the smoke test; headroom for a cold one


class GateFailure(Exception):
    """Raised for any violation or unverifiable input; the message names the offender."""


def _load(path: str | Path) -> dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise GateFailure(f"cannot read JSON from {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise GateFailure(f"{path}: expected a JSON object")
    return data


def _env(rev: dict[str, Any], label: str) -> list[dict[str, Any]]:
    try:
        env = rev["spec"]["containers"][0].get("env") or []
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise GateFailure(f"{label}: no spec.containers[0] in revision JSON") from exc
    if not isinstance(env, list) or not all(isinstance(e, dict) and "name" in e for e in env):
        raise GateFailure(f"{label}: malformed env list")
    return env


def config_view(rev: dict[str, Any], label: str) -> dict[str, Any]:
    """The parts of a revision that must match prod, env minus the allowlisted names."""
    spec = rev.get("spec") or {}
    kept = [e for e in _env(rev, label) if e["name"] not in PARITY_ALLOWLIST]
    return {
        "env": sorted(kept, key=lambda e: e["name"]),
        "limits": (spec.get("containers") or [{}])[0].get("resources", {}).get("limits"),
        "concurrency": spec.get("containerConcurrency"),
        "timeout": spec.get("timeoutSeconds"),
        "serviceAccount": spec.get("serviceAccountName"),
        "maxScale": ((rev.get("metadata") or {}).get("annotations") or {}).get(
            "autoscaling.knative.dev/maxScale"
        ),
    }


def check_parity(prev: dict[str, Any], new: dict[str, Any]) -> None:
    """Raise GateFailure unless parity holds and the new revision has DISABLE_API_DOCS=true."""
    a, b = config_view(prev, "serving revision"), config_view(new, "new revision")
    if a != b:
        diff = [k for k in a if a[k] != b[k]]
        raise GateFailure(
            f"new revision differs from the serving revision in: {', '.join(diff)} "
            f"(serving={json.dumps(a[diff[0]], sort_keys=True)} "
            f"new={json.dumps(b[diff[0]], sort_keys=True)})"
        )
    flags = [e for e in _env(new, "new revision") if e["name"] == FLAG]
    if len(flags) != 1 or flags[0].get("value") != "true" or "valueFrom" in flags[0]:
        raise GateFailure(
            f"new revision must carry {FLAG}=true as a literal value exactly once; got {flags}"
        )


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
    p = sub.add_parser("parity")
    p.add_argument("prev")
    p.add_argument("new")
    r = sub.add_parser("routes")
    r.add_argument("--base-url", required=True)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "parity":
            check_parity(_load(args.prev), _load(args.new))
            print(f"config parity OK (env allowlist: {sorted(PARITY_ALLOWLIST)}); {FLAG}=true")
        else:
            check_routes(args.base_url)
            print(f"docs hidden OK: {HIDDEN_PATHS} -> 404; {LIVE_PATHS} -> 200")
    except GateFailure as exc:
        print(f"FAIL  {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
