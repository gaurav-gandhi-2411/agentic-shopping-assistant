"""Index refresh orchestrator: gates and create-only publish (Wave 1b V3(c), catalogue refresh).

    python scripts/ops/refresh_index.py --work-dir <dir> (--bucket <name> | --hf | --local-store <dir>)
        --built-dir <dir> --fetch-summary fetch.json [--publish] [--summary-out refresh-summary.json]

The fetch and build happen BEFORE this script, in the incremental builder (``delta_fetch.py`` ->
``incremental_build.py`` -> ``state_to_build_dir.py``: docs/ops/catalogue-refresh-integration.md);
``--built-dir`` is the directory of index files that last step wrote and ``--fetch-summary`` the
``fetch.json`` of the fetch step. This script keeps the part V3c owns:

Stages: plan (stores with refresh_enabled) -> previous (newest build with a manifest) -> fetch gate
(from ``fetch.json``: >= 50 % of the refreshable stores fetched) -> build id (strictly newer than the
previous one) -> manifest (the existing ``make_build_manifest`` verifier, incl. the +-30 % total gate)
-> validate (per-store counts) -> publish (create-only, ``refresh_store.py``; ONLY with ``--publish``).

DRY RUN IS THE DEFAULT: without ``--publish`` the store is wrapped read-only, nothing is uploaded and
nothing is rolled out. Any failure leaves the bucket untouched (publish is the last stage, manifest
last within it), writes ``--summary-out`` with the failing stage and exits non-zero.

``--hf`` compares with the previous build in the private Hugging Face copy and can only be a dry run. ``--bucket``
never downloads: a previous build in the bucket stops it, until publishing also updates the copy.

Exit codes: 0 ok | 2 usage/config | 3 fetch gate | 4 build | 5 validation | 6 publish | 7 internal.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parents[1]), str(_HERE.parent), str(_HERE.parent / "ci")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_index  # noqa: E402
import refresh_store as rs  # noqa: E402

from src.config.store_registry import refreshable_stores  # noqa: E402
from src.retrieval.build_manifest import (  # noqa: E402
    MANIFEST_NAME,
    BuildManifest,
    BuildValidationError,
    load_manifest,
    now_build_id,
    write_manifest,
)

EXIT_OK, EXIT_USAGE, EXIT_FETCH, EXIT_BUILD, EXIT_VALIDATE, EXIT_PUBLISH, EXIT_INTERNAL = (
    0,
    2,
    3,
    4,
    5,
    6,
    7,
)
MIN_FRESH_STORE_RATIO = 0.5  # fewer fresh stores than this and the "refresh" is mostly a re-publish
STORE_DROP_LIMIT = 0.5  # a store losing more than half its items is a broken feed, not a sale
STORE_DROP_MIN_ITEMS = 20  # tiny stores swing too much for a ratio gate
MAX_MANIFEST_BYTES = 8 * 1024 * 1024
FRESH_STATUSES = frozenset({"ok", "partial"})  # delta_fetch outcomes that brought fresh data


class RefreshError(Exception):
    """A stage failed. ``code`` is a short machine code, ``exit_code`` the process exit code."""

    def __init__(self, stage: str, code: str, message: str, exit_code: int) -> None:
        super().__init__(f"{stage}/{code}: {message}")
        self.stage, self.code, self.message, self.exit_code = stage, code, message, exit_code


@dataclass
class Summary:
    """Machine-readable result, written on success AND failure."""

    ok: bool = False
    dry_run: bool = True
    stage: str = "plan"
    exit_code: int = EXIT_INTERNAL
    build_id: str | None = None
    previous_build_id: str | None = None
    published: bool = False
    failure: dict[str, str] | None = None
    fresh_stores: int = 0
    refreshable_stores: int = 0
    total_items: int | None = None
    count_delta_pct: float | None = None
    stores: list[dict[str, Any]] = field(default_factory=list)
    store_counts: dict[str, dict[str, int | None]] = field(default_factory=dict)
    timings_s: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def fresh_slugs(fetch_summary: dict[str, Any], refreshable: frozenset[str]) -> frozenset[str]:
    """Refreshable stores whose fetch outcome brought fresh data (``ok`` or ``partial``)."""
    stores = fetch_summary.get("stores")
    if not isinstance(stores, list):
        raise RefreshError("fetch", "bad_fetch_summary", "no stores list in fetch.json", EXIT_FETCH)
    return (
        frozenset(str(r.get("slug")) for r in stores if r.get("status") in FRESH_STATUSES)
        & refreshable
    )


def check_fetch_health(fresh: frozenset[str], refreshable: frozenset[str]) -> None:
    """Fail when too few refreshable stores produced fresh rows."""
    if not refreshable or len(fresh) / len(refreshable) < MIN_FRESH_STORE_RATIO:
        raise RefreshError(
            "fetch",
            "too_few_fresh_stores",
            f"{len(fresh)}/{len(refreshable)} refreshable stores fetched (need >= "
            f"{MIN_FRESH_STORE_RATIO:.0%})",
            EXIT_FETCH,
        )


def validate_store_counts(
    manifest: BuildManifest, previous: BuildManifest | None
) -> dict[str, dict[str, int | None]]:
    """Per-store gate against the previous build. Returns ``slug -> {previous, new}``.

    Fails when a store that had items disappears, or one with >= ``STORE_DROP_MIN_ITEMS`` items
    loses more than ``STORE_DROP_LIMIT`` of them. (The +-30 % total gate already ran in
    ``make_manifest``.)
    """
    new = {s.slug: s.items for s in manifest.stores}
    old = {s.slug: s.items for s in previous.stores} if previous else {}
    problems = []
    for slug in sorted(set(new) | set(old)):
        p, n = old.get(slug, 0), new.get(slug, 0)
        if p > 0 and n == 0:
            problems.append(f"{slug}: {p} -> 0")
        elif p >= STORE_DROP_MIN_ITEMS and n < p * (1 - STORE_DROP_LIMIT):
            problems.append(f"{slug}: {p} -> {n}")
    if problems:
        raise RefreshError("validate", "store_count_drop", "; ".join(problems[:10]), EXIT_VALIDATE)
    return {s: {"previous": old.get(s), "new": new.get(s)} for s in sorted(set(new) | set(old))}


def previous_build(
    store: rs.BuildStore, work: Path
) -> tuple[str | None, BuildManifest | None, Path]:
    """Newest build that has a manifest (its manifest is copied to ``work/previous``)."""
    prev_dir = work / "previous"
    prev_dir.mkdir(parents=True, exist_ok=True)
    for build_id in reversed(store.list_build_ids()):
        if MANIFEST_NAME not in store.list_objects(build_id):
            continue  # half-published build: invisible to the loader, ignored here too
        try:
            raw = store.read_object(build_id, MANIFEST_NAME, MAX_MANIFEST_BYTES)
            (prev_dir / MANIFEST_NAME).write_bytes(raw)
            return build_id, load_manifest(prev_dir), prev_dir
        except (rs.StoreError, BuildValidationError) as exc:
            # Fail closed: a previous build we cannot read means the gates cannot run.
            raise RefreshError(
                "previous", "previous_unreadable", str(exc)[:200], EXIT_VALIDATE
            ) from exc
    return None, None, prev_dir


def run_refresh(
    *,
    work: Path,
    store: rs.BuildStore,
    built_dir: Path,
    fetch_summary: dict[str, Any],
    publish: bool,
    git_sha: str,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    only: frozenset[str] | None = None,
) -> Summary:
    """Run every stage; never raises for a stage failure (it is in the returned summary).

    ``built_dir`` holds the index files of the build to publish; the manifest is written into it.
    """
    import make_build_manifest as mbm  # noqa: PLC0415 - needs faiss/pandas

    s = Summary(dry_run=not publish)
    t0 = time.monotonic()

    def stage(name: str) -> None:
        s.stage = name
        s.timings_s[name] = round(time.monotonic() - t0, 2)

    try:
        stage("plan")
        refreshable = refreshable_stores() if only is None else refreshable_stores() & only
        s.refreshable_stores = len(refreshable)
        if not refreshable:
            raise RefreshError("plan", "no_stores", "no refreshable stores selected", EXIT_USAGE)
        work.mkdir(parents=True, exist_ok=True)

        stage("previous")
        prev_id, prev, _ = previous_build(store, work)
        s.previous_build_id = prev_id
        if prev is None:
            s.notes.append("no previous build: count gates skipped (first publish)")

        stage("fetch")
        fresh = fresh_slugs(fetch_summary, refreshable)
        s.stores = [
            {k: r.get(k) for k in ("slug", "status", "detail", "mode", "items")}
            for r in fetch_summary["stores"]
            if r.get("slug") in refreshable
        ]
        s.fresh_stores = len(fresh)
        check_fetch_health(fresh, refreshable)

        stage("build")
        if not built_dir.is_dir():
            raise RefreshError(
                "build", "no_build_dir", f"{built_dir} is not a directory", EXIT_BUILD
            )
        build_id = now_build_id(now())
        if prev_id is not None and build_id <= prev_id:
            raise RefreshError(
                "build", "build_id_not_newer", f"{build_id} <= {prev_id}", EXIT_BUILD
            )
        s.build_id = build_id

        stage("manifest")
        try:
            manifest = mbm.make_manifest(
                built_dir, build_id=build_id, git_sha=git_sha, built_at=now(), previous=prev
            )
        except mbm.Refused as exc:
            raise RefreshError(
                "manifest", "manifest_refused", str(exc)[:300], EXIT_VALIDATE
            ) from exc
        fetched_at = now().isoformat()
        old_at = {e.slug: e.source_updated_at for e in (prev.stores if prev else [])}
        for entry in manifest.stores:
            entry.source_updated_at = fetched_at if entry.slug in fresh else old_at.get(entry.slug)
        write_manifest(built_dir, manifest)
        s.total_items = manifest.total_items
        s.count_delta_pct = manifest.validation.count_delta_pct

        stage("validate")
        s.store_counts = validate_store_counts(manifest, prev)

        stage("publish")
        if publish:
            try:
                store.create_build(built_dir, build_id)
            except rs.StoreError as exc:
                raise RefreshError(
                    "publish", "publish_failed", str(exc)[:300], EXIT_PUBLISH
                ) from exc
            s.published = True
        else:
            s.notes.append("dry run: nothing uploaded, no rollout")
        s.ok, s.exit_code = True, EXIT_OK
    except RefreshError as exc:
        s.exit_code = exc.exit_code
        s.failure = {"stage": exc.stage, "code": exc.code, "message": exc.message}
    except Exception as exc:  # noqa: BLE001 - the summary must exist even for a bug
        s.exit_code = EXIT_INTERNAL
        s.failure = {"stage": s.stage, "code": "internal", "message": type(exc).__name__}
    s.timings_s["total"] = round(time.monotonic() - t0, 2)
    return s


def main(argv: list[str] | None = None, environ: Mapping[str, str] | None = None) -> int:
    """CLI entry point; returns the exit code and always writes the summary when asked."""
    env = os.environ if environ is None else environ
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work-dir", type=Path, required=True)
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--bucket", help="GCS bucket name (production store)")
    where.add_argument("--hf", action="store_true", help="private Hugging Face copy (dry run only)")
    where.add_argument("--local-store", type=Path, help="directory laid out like the bucket")
    ap.add_argument("--publish", action="store_true", help="really publish (default: dry run)")
    ap.add_argument("--built-dir", type=Path, required=True, help="index files of the build")
    ap.add_argument("--fetch-summary", type=Path, required=True, help="delta_fetch fetch.json")
    ap.add_argument("--stores", default=None, help="comma-separated subset (debug)")
    ap.add_argument("--git-sha", default=None)
    ap.add_argument("--summary-out", type=Path, default=None)
    args = ap.parse_args(argv)

    git_sha = args.git_sha or env.get("GITHUB_SHA") or env.get("GIT_SHA") or ""
    if args.publish and args.bucket and env.get("GITHUB_REF") != "refs/heads/master":
        print("REFUSED: --publish to a bucket only runs on refs/heads/master", file=sys.stderr)
        return EXIT_USAGE
    if not git_sha.strip():
        print("REFUSED: no git sha (--git-sha or GITHUB_SHA)", file=sys.stderr)
        return EXIT_USAGE

    if args.publish and args.hf:
        print("REFUSED: --publish needs a store that can be written", file=sys.stderr)
        return EXIT_USAGE
    try:
        store: rs.BuildStore = (
            rs.GcsBuildStore(args.bucket)
            if args.bucket
            else rs.HfBuildStore(eval_index.load_pin()["repo"])
            if args.hf
            else rs.LocalBuildStore(args.local_store)
        )
    except rs.StoreError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if not args.publish:
        store = rs.ReadOnlyStore(store)
    try:
        fetch_summary = json.loads(args.fetch_summary.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"REFUSED: cannot read --fetch-summary: {exc}", file=sys.stderr)
        return EXIT_USAGE
    only = frozenset(args.stores.split(",")) if args.stores else None
    summary = run_refresh(
        work=args.work_dir,
        store=store,
        built_dir=args.built_dir,
        fetch_summary=fetch_summary,
        publish=args.publish,
        git_sha=git_sha,
        only=only,
    )
    text = json.dumps(summary.__dict__, indent=2, sort_keys=True)
    if args.summary_out:
        args.summary_out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return summary.exit_code


if __name__ == "__main__":
    sys.exit(main())
