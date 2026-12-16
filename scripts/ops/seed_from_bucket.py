"""Seed the previous index-state from the build the bucket currently holds (catalogue refresh).

    python -X utf8 -I scripts/ops/seed_from_bucket.py (--bucket NAME | --local-store DIR) \
        --work-dir seed_dl --out seed/index-state.npz

Reads the NEWEST build that has a manifest (the one the loader would pick) through the V3c build
store, read-only: five files (catalogue.parquet, dense.faiss, clip.faiss and the two id files) are
copied into ``--work-dir``, each verified against the sha256 and size in ``build_manifest.json``
BEFORE it is used, then handed to ``seed_state_from_served.build_seed`` (the rollout base of
docs/ops/incremental-build-rules.md section 8). A build without CLIP files cannot seed the CLIP half
of the state and is refused: seeding with fake CLIP vectors would put wrong vectors in the index.

Exit 0 on success, 2 when there is no usable build or anything fails to line up (fail closed).
It has no write path to the store: it never calls ``create_build`` / ``set_custom_time``.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parents[1])):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import refresh_store as rs  # noqa: E402
import seed_state_from_served as seed  # noqa: E402

from src.refresh import state as st  # noqa: E402
from src.retrieval.build_manifest import MANIFEST_NAME, BuildManifest  # noqa: E402

NEEDED = (
    "catalogue.parquet",
    "dense.faiss",
    "dense_article_ids.npy",
    "clip.faiss",
    "clip_article_ids.npy",
)
MAX_FILE_BYTES = 2 * 1024**3  # a runner holds one file at a time; refuse anything absurd


class SeedFromBucketError(Exception):
    """No usable build, or a file does not match its manifest."""


def newest_build_with_manifest(store: rs.BuildStore) -> str:
    """Id of the newest build whose manifest exists (a half-published build is skipped)."""
    for build_id in reversed(store.list_build_ids()):
        if MANIFEST_NAME in store.list_objects(build_id):
            return build_id
    raise SeedFromBucketError("the bucket holds no build with a manifest")


def download_build_files(store: rs.BuildStore, build_id: str, dest: Path) -> dict[str, Path]:
    """Copy the files a seed needs into ``dest``, verified against the manifest; returns name -> path."""
    try:
        manifest = BuildManifest.model_validate_json(
            store.read_object(build_id, MANIFEST_NAME, 8 * 1024 * 1024)
        )
    except (rs.StoreError, ValueError) as exc:
        raise SeedFromBucketError(f"manifest of {build_id} unreadable: {str(exc)[:200]}") from exc
    listed = {f.name: f for f in manifest.files}
    missing = [n for n in NEEDED if n not in listed]
    if missing:
        raise SeedFromBucketError(f"build {build_id} lacks {', '.join(missing)} (cannot seed)")
    dest.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for name in NEEDED:
        entry = listed[name]
        if entry.size_bytes > MAX_FILE_BYTES:
            raise SeedFromBucketError(f"{name} is {entry.size_bytes} bytes: refused")
        try:
            data = store.read_object(build_id, name, MAX_FILE_BYTES)
        except rs.StoreError as exc:
            raise SeedFromBucketError(f"cannot read {name}: {str(exc)[:200]}") from exc
        if len(data) != entry.size_bytes or hashlib.sha256(data).hexdigest() != entry.sha256:
            raise SeedFromBucketError(f"{name} does not match the manifest (size or sha256)")
        path = dest / name
        path.write_bytes(data)
        out[name] = path
    return out


def seed_from_store(store: rs.BuildStore, work_dir: Path) -> tuple[str, st.IndexState]:
    """``(build id, state)`` for the newest build in ``store``."""
    build_id = newest_build_with_manifest(store)
    files = download_build_files(store, build_id, work_dir / build_id)
    try:
        state = seed.build_seed(
            files["catalogue.parquet"],
            files["dense.faiss"],
            files["dense_article_ids.npy"],
            files["clip.faiss"],
            files["clip_article_ids.npy"],
        )
    except (seed.SeedError, OSError, ValueError) as exc:
        raise SeedFromBucketError(f"build {build_id} does not line up: {str(exc)[:200]}") from exc
    return build_id, state


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--bucket")
    where.add_argument("--local-store", type=Path)
    ap.add_argument("--work-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    inner: rs.BuildStore = (
        rs.GcsBuildStore(a.bucket) if a.bucket else rs.LocalBuildStore(a.local_store)
    )
    store = rs.ReadOnlyStore(inner)
    try:
        build_id, state = seed_from_store(store, a.work_dir)
    except (SeedFromBucketError, rs.StoreError) as exc:
        print(f"refusing to seed: {exc}", file=sys.stderr)
        return 2
    a.out.parent.mkdir(parents=True, exist_ok=True)
    st.write_state(state, a.out)
    stores = len({r.store for r in state.rows})
    print(f"seeded {len(state.rows)} rows, {stores} stores from build {build_id} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
