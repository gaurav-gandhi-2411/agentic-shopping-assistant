"""Index-rollout guards used by the refresh workflow and deploy.yml (Wave 1b V3(c), part C).

    # pre-rollout: the revision we would roll back to must still be able to load its pinned build
    python scripts/ops/rollout_checks.py preflight --prev-revision-json rev-prev.json --bucket <name>

``preflight`` lists the bucket (publisher identity), reads the build's manifest from the private Hugging Face
copy (HF_TOKEN; the bucket is never downloaded from: docs/ops/ci-index-cost.md) and writes nothing.
Exit 0 ok, 1 a check failed (refuse the rollout), 2 unreadable input.

Pre-rollout rationale: auto-rollback sends traffic back to the previous revision, which is pinned to
the previous build. If the bucket lifecycle rule has already deleted that build, the "rollback" would
land on a revision that can only serve the legacy fallback and fails /readyz. Refuse the rollout
instead (and alert) while the rollback is still safe.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE), str(_HERE.parent / "ci")]
import eval_index  # noqa: E402
import refresh_store as rs  # noqa: E402

PIN_ENV = "INDEX_BUILD_ID"
MAX_MANIFEST_BYTES = 8 * 1024 * 1024


class CheckInputError(Exception):
    """Unreadable or malformed input (fail closed)."""


def revision_pin(revision: Mapping[str, Any]) -> str | None:
    """``INDEX_BUILD_ID`` of a revision JSON; None when unset (legacy) or not a valid build id."""
    try:
        env = revision["spec"]["containers"][0].get("env") or []
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise CheckInputError("revision JSON has no spec.containers[0]") from exc
    for item in env:
        if item.get("name") == PIN_ENV:
            value = item.get("value")
            return (
                value if isinstance(value, str) and rs.BUILD_ID_RE.fullmatch(value) else "<invalid>"
            )
    return None


def preflight_problem(
    prev_pin: str | None, store: rs.BuildStore, copy: rs.BuildStore | None = None
) -> str | None:
    """Why the previous revision could not reload its pinned build, or None when it can.

    ``prev_pin`` None (the previous revision serves the legacy flat index) is fine: ``unified/`` is
    never touched by retention. Otherwise the build must have a readable manifest and EVERY file the
    manifest lists, with the listed size. ``store`` is listed; the manifest is read from ``copy`` when given.
    """
    if prev_pin is None:
        return None
    if prev_pin == "<invalid>" or not rs.BUILD_ID_RE.fullmatch(prev_pin):
        return "previous revision has a malformed INDEX_BUILD_ID"
    try:
        objects = store.list_objects(prev_pin)
        if rs.MANIFEST_NAME not in objects:
            return f"previous build {prev_pin} is gone from the bucket (no manifest)"
        manifest = json.loads((copy or store).read_object(prev_pin, rs.MANIFEST_NAME, MAX_MANIFEST_BYTES))
        listed = {f["name"]: int(f["size_bytes"]) for f in manifest["files"]}
    except rs.StoreError as exc:
        return f"cannot read previous build {prev_pin}: {exc}"
    except (ValueError, KeyError, TypeError) as exc:
        return f"previous build {prev_pin} has an unreadable manifest ({type(exc).__name__})"
    for name, size in sorted(listed.items()):
        if objects.get(name) != size:
            return f"previous build {prev_pin}: {name} missing or wrong size"
    return None


def _load(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CheckInputError(f"cannot read {path.name}: {type(exc).__name__}") from exc


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pf = sub.add_parser("preflight")
    pf.add_argument("--prev-revision-json", type=Path, required=True)
    pf.add_argument("--bucket", required=True)
    args = ap.parse_args(argv)
    try:
        pin = revision_pin(_load(args.prev_revision_json))
        # a revision on the legacy index needs no check, so no token either
        copy = rs.HfBuildStore(eval_index.load_pin()["repo"]) if pin else None
        problem = preflight_problem(pin, rs.ReadOnlyStore(rs.GcsBuildStore(args.bucket)), copy)
        if problem:
            print(f"::error::pre-rollout check failed, refusing the rollout: {problem}")
            return 1
        print(f"pre-rollout check OK (previous pin: {pin or 'none, legacy index'})")
        return 0
    except (CheckInputError, rs.StoreError, ValueError) as exc:
        print(f"::error::{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
