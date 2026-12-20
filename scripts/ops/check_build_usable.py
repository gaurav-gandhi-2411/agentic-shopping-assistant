"""Rollout preflight: is ``builds/<id>/`` safe to pin a new Cloud Run revision to? (verifier MED-2)

    python scripts/ops/check_build_usable.py --bucket <name> --build-id <UTC id>

Exit 0 only when the build exists, is complete (its manifest object is present: the manifest is
uploaded last, so a half upload has none) and NO object under it carries a ``customTime``.

Why: retention marks old builds with ``customTime`` and the bucket lifecycle rule deletes them one
day later (soft delete is OFF). A revision pinned to such a build would fail its next cold start.
Builds that already carry a mark are never re-examined by retention, so ``deploy.yml`` (index
rollout mode) refuses them here, before any Cloud Run change.

Fail closed: an empty listing, any read or auth error, or a malformed id exits non-zero. Runs with
the READ-ONLY CI index reader (``roles/storage.objectViewer``; customTime is object metadata), never
with a write-capable identity. Messages carry ids and fixed text only, never raw API errors.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import refresh_store as rs  # noqa: E402

EXIT_OK, EXIT_REFUSED, EXIT_USAGE, EXIT_STORE = 0, 1, 2, 4


def problems(store: rs.BuildStore, build_id: str) -> list[str]:
    """Reasons ``build_id`` must not be rolled out (empty list = usable).

    Raises:
        rs.StoreError: not a build id, or the store refused a read (callers fail closed).
    """
    objects = store.list_objects(build_id)
    if not objects:
        return [f"builds/{build_id}/ does not exist or is empty"]
    out: list[str] = []
    if rs.MANIFEST_NAME not in objects:
        out.append(f"builds/{build_id}/ is incomplete: {rs.MANIFEST_NAME} is missing")
    marked = sorted(n for n, t in store.object_custom_times(build_id).items() if t is not None)
    if marked:
        out.append(
            f"builds/{build_id}/ carries a customTime on {len(marked)} of {len(objects)} objects "
            "(marked for deletion by the retention lifecycle rule)"
        )
    return out


def main(argv: list[str] | None = None, *, store: rs.BuildStore | None = None) -> int:
    """CLI entry point (``store`` is injectable for tests)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--build-id", required=True)
    args = ap.parse_args(argv)
    if not rs.BUILD_ID_RE.fullmatch(args.build_id):
        print("::error::index_build_id is not a build id (YYYYMMDDTHHMMSSZ)", file=sys.stderr)
        return EXIT_USAGE
    try:
        base: rs.BuildStore = store if store is not None else rs.GcsBuildStore(args.bucket)
        found = problems(base, args.build_id)
    except Exception as exc:  # noqa: BLE001 - google/auth errors are imported lazily; fail closed
        detail = str(exc) if isinstance(exc, rs.StoreError) else type(exc).__name__
        print(
            f"::error::cannot verify build {args.build_id} ({detail}); refusing to roll it out",
            file=sys.stderr,
        )
        return EXIT_STORE
    if found:
        for reason in found:
            print(f"::error::refusing to roll out {args.build_id}: {reason}", file=sys.stderr)
        return EXIT_REFUSED
    print(f"build {args.build_id} is complete and carries no customTime: usable")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
