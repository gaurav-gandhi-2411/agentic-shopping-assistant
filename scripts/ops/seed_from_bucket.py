"""Seed the previous index-state from the build the bucket currently holds (catalogue refresh).

    python -X utf8 -I scripts/ops/seed_from_bucket.py (--bucket NAME | --local-store DIR) \
        --work-dir seed_dl --out seed/index-state.npz

Reads the NEWEST build that has a manifest (the one the loader would pick) through the V3c build
store, read-only: five files (catalogue.parquet, dense.faiss, clip.faiss and the two id files) are
copied into ``--work-dir``, each verified against the sha256 and size in ``build_manifest.json``
BEFORE it is used, then handed to ``seed_state_from_served.build_seed`` (the rollout base of
docs/ops/incremental-build-rules.md section 8). A build without CLIP files cannot seed the CLIP half
of the state and is refused: seeding with fake CLIP vectors would put wrong vectors in the index.

When the bucket holds NO build with a manifest at all (before the first publish), prod still serves
the LEGACY layout (``unified/unified/`` + ``unified/clip/unified/``); the five files are then read from there
(``legacy-served``, no manifest to verify against: ``build_seed`` fails closed on any misalignment).
A manifested build always wins, and a build that exists but is broken is an error, never a fallback.
The seed holds EXACTLY the rows prod serves: the stored index also carries the non-public stores
(myntra, flipkart, bhasinbrothers, priyaasi: 23,018 of 112,425 rows on 2026-12-26), which the API
drops at load (``src/retrieval/snapshot.py::public_catalogue``). They are dropped here too, after the
alignment checks, and their per-store counts are recorded.

A build also carries the crawl position of every store (``crawl_state.json.gz``). It is restored into
the state, for the public stores that have rows, so the run resumes where the last one stopped. When
it is missing, unreadable or belongs to another catalogue it is ignored with a warning: the rows are
seeded all the same and every store starts with its sitemap, as after a legacy seed.

COST: every byte read here is billed (docs/ops/ci-index-cost.md). ``--work-dir`` is therefore also a cache:
a file already there is used, not read again, when its sha256 is the one in the build's manifest (legacy
layout: the one in ``evals/index_pin.json``, and only while the bucket still holds the pinned generations).
``--plan`` reads metadata only and prints the cache key and the bytes a seed would download.

The source used and each file's size/sha256 are printed and written to ``seed_source.json`` next to
``--out``.

Exit 0 on success, 2 when there is no usable source or anything fails to line up (fail closed).
It has no write path to the store: it never calls ``create_build`` / ``set_custom_time``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parents[1])):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import refresh_store as rs  # noqa: E402
import seed_state_from_served as seed  # noqa: E402

from src.config.store_registry import public_stores  # noqa: E402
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
PIN_FILE = _HERE.parents[1] / "evals" / "index_pin.json"
SOURCE_FILE = "seed_source.json"  # written next to --out
LEGACY_SOURCE = "legacy-served"
# What prod serves today. INDEX_STORE_URI=gs://<bucket>/unified/ is a PREFIX: the loader
# (src/retrieval/index_store.py) appends `unified/` and `clip/unified/` to it, hence the doubled
# segment. The bucket also has a root-level clip/ tree (old per-brand indexes) that prod never reads.
LEGACY_KEYS = {
    "catalogue.parquet": "unified/unified/catalogue.parquet",
    "dense.faiss": "unified/unified/dense.faiss",
    "dense_article_ids.npy": "unified/unified/dense_article_ids.npy",
    "clip.faiss": "unified/clip/unified/clip.faiss",
    "clip_article_ids.npy": "unified/clip/unified/clip_article_ids.npy",
}


class SeedFromBucketError(Exception):
    """No usable build, or a file does not match its manifest."""


class NoManifestedBuildError(SeedFromBucketError):
    """The bucket holds no build with a manifest (the only case that may fall back to legacy)."""


def newest_build_with_manifest(store: rs.BuildStore) -> str:
    """Id of the newest build whose manifest exists (a half-published build is skipped)."""
    for build_id in reversed(store.list_build_ids()):
        if MANIFEST_NAME in store.list_objects(build_id):
            return build_id
    raise NoManifestedBuildError("the bucket holds no build with a manifest")


def _holds(path: Path, size: int, sha256: str) -> bool:
    """Whether ``path`` is exactly the wanted file."""
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == sha256


def legacy_pin(store: rs.BuildStore) -> dict[str, dict[str, Any]]:
    """name -> pinned size and sha256 of the legacy files, or ``{}`` when the bucket holds other ones."""
    pinned = {f["key"]: f for f in json.loads(PIN_FILE.read_text(encoding="utf-8"))["files"]}
    try:
        same = all(
            key in pinned and store.stat_key(key) == (pinned[key]["generation"], pinned[key]["size"])
            for key in LEGACY_KEYS.values()
        )
    except rs.StoreError:
        same = False  # the read below names the missing file
    return {name: pinned[key] for name, key in LEGACY_KEYS.items()} if same else {}


def download_legacy_files(store: rs.BuildStore, dest: Path) -> dict[str, Path]:
    """The five served legacy objects in ``dest`` (read-only); returns name -> path."""
    dest.mkdir(parents=True, exist_ok=True)
    pin = legacy_pin(store)
    out: dict[str, Path] = {}
    for name, key in LEGACY_KEYS.items():
        if name in pin and _holds(dest / name, pin[name]["size"], pin[name]["sha256"]):
            out[name] = dest / name
            continue
        try:
            data = store.read_key(key, MAX_FILE_BYTES)
        except rs.StoreError as exc:
            raise SeedFromBucketError(f"cannot read legacy {key}: {str(exc)[:200]}") from exc
        if name in pin and hashlib.sha256(data).hexdigest() != pin[name]["sha256"]:
            raise SeedFromBucketError(f"legacy {key} does not match evals/index_pin.json")
        path = dest / name
        path.write_bytes(data)
        out[name] = path
    return out


def _wanted_files(store: rs.BuildStore, build_id: str) -> dict[str, Any]:
    """name -> manifest entry of the files a seed needs."""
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
    for name in NEEDED:
        if listed[name].size_bytes > MAX_FILE_BYTES:
            raise SeedFromBucketError(f"{name} is {listed[name].size_bytes} bytes: refused")
    return {name: listed[name] for name in NEEDED}


def download_build_files(store: rs.BuildStore, build_id: str, dest: Path) -> dict[str, Path]:
    """The files a seed needs in ``dest``, verified against the manifest; returns name -> path."""
    dest.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for name, entry in _wanted_files(store, build_id).items():
        if _holds(dest / name, entry.size_bytes, entry.sha256):
            out[name] = dest / name
            continue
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


def plan(store: rs.BuildStore, work_dir: Path) -> dict[str, str]:
    """What the next seed would download, from metadata and the manifest only.

    ``key``: the cache key of the source; ``need_bytes``: bytes still to read (the manifest itself, some KB,
    is not counted); ``save``: whether the files to read are worth caching under that key.
    """
    crawl = 0
    try:
        build_id = newest_build_with_manifest(store)
    except NoManifestedBuildError:
        pin = legacy_pin(store)
        dest, key = work_dir / LEGACY_SOURCE, f"refresh-build-{LEGACY_SOURCE}"
        if not pin:  # other files than the pinned ones: nothing to verify a cached copy against
            total = sum(store.stat_key(k)[1] for k in LEGACY_KEYS.values())
            return {"key": f"{key}-unpinned", "need_bytes": str(total), "save": "false"}
        want = {n: (f["size"], f["sha256"]) for n, f in pin.items()}
        digest = hashlib.sha256("".join(sorted(s for _, s in want.values())).encode()).hexdigest()
        key = f"{key}-{digest[:16]}"
    else:
        dest, key = work_dir / build_id, f"refresh-build-{build_id}"
        want = {n: (e.size_bytes, e.sha256) for n, e in _wanted_files(store, build_id).items()}
        crawl = store.list_objects(build_id).get(st.CRAWL_STATE_FILE, 0)  # read on every run
    left = sum(size for n, (size, sha) in want.items() if not _holds(dest / n, size, sha))
    return {"key": key, "need_bytes": str(left + crawl), "save": "true" if left else "false"}


def served_rows_only(state: st.IndexState) -> tuple[st.IndexState, dict[str, int]]:
    """``(state with only the rows prod serves, dropped rows per store)``.

    Same whitelist as the API (``public_stores()``; an unregistered store fails closed), but it
    ignores ``INCLUDE_NON_PUBLIC_STORES``: that switch is for local development and must never put
    a hidden store in a seed. A public store that opted out of the refresh keeps its rows, as it
    keeps being served.
    """
    public = public_stores()
    rows = [r for r in state.rows if r.store in public]
    dropped = Counter(r.store for r in state.rows if r.store not in public)
    if not rows:
        raise SeedFromBucketError("the index holds no row of a public store: nothing to seed")
    status = {s: v for s, v in state.store_status.items() if s in public}
    served = st.IndexState(
        rows, status, state.built_at, state.store_meta, embedder_model=state.embedder_model
    )
    return served, dict(sorted(dropped.items()))


def _build_state(files: dict[str, Path], label: str) -> tuple[st.IndexState, dict[str, int]]:
    """The served rows of the five files, plus the non-public rows left out per store."""
    try:
        state = seed.build_seed(
            files["catalogue.parquet"],
            files["dense.faiss"],
            files["dense_article_ids.npy"],
            files["clip.faiss"],
            files["clip_article_ids.npy"],
        )
    except (seed.SeedError, OSError, ValueError) as exc:
        raise SeedFromBucketError(f"{label} does not line up: {str(exc)[:200]}") from exc
    return served_rows_only(state)


def restore_positions(
    store: rs.BuildStore, build_id: str, catalogue: Path, state: st.IndexState
) -> str:
    """Put the build's crawl positions into ``state.store_meta``; returns what happened."""
    try:
        if st.CRAWL_STATE_FILE not in store.list_objects(build_id):
            return "missing: every store starts with its sitemap"
        data = store.read_object(build_id, st.CRAWL_STATE_FILE, MAX_FILE_BYTES)
        found, malformed = st.parse_crawl_state(
            data, hashlib.sha256(catalogue.read_bytes()).hexdigest()
        )
    except (st.StateError, rs.StoreError) as exc:
        return f"ignored ({str(exc)[:200]}): every store starts with its sitemap"
    except Exception as exc:  # noqa: BLE001 - a transport error of an OPTIONAL object: the rows are
        # already verified, and a failed seed would stop the whole run (google errors vary by type)
        return f"ignored ({type(exc).__name__}): every store starts with its sitemap"
    usable = {r.store for r in state.rows}  # only public stores are left at this point
    state.store_meta = {s: m for s, m in found.items() if s in usable}
    said = f"restored for {len(state.store_meta)} of {len(usable)} stores"
    if malformed:
        return f"ignored as malformed for {', '.join(malformed[:5])} ({len(malformed)}); {said}"
    return said


def seed_from_store(store: rs.BuildStore, work_dir: Path) -> tuple[str, st.IndexState]:
    """``(build id, state)`` for the newest build in ``store`` (no legacy fallback)."""
    build_id = newest_build_with_manifest(store)
    files = download_build_files(store, build_id, work_dir / build_id)
    state = _build_state(files, f"build {build_id}")[0]
    restore_positions(store, build_id, files["catalogue.parquet"], state)
    return build_id, state


def seed_with_fallback(
    store: rs.BuildStore, work_dir: Path
) -> tuple[dict[str, Any], st.IndexState]:
    """``(source record, state)``: the newest manifested build, else the legacy served layout.

    Only "no build with a manifest" falls back; a build that exists but fails its checks raises.
    The record names the source (``builds/<id>`` or ``legacy-served``) and each file's size/sha256.
    """
    try:
        build_id = newest_build_with_manifest(store)
    except NoManifestedBuildError:
        source = LEGACY_SOURCE
        files = download_legacy_files(store, work_dir / LEGACY_SOURCE)
    else:
        source = f"builds/{build_id}"
        files = download_build_files(store, build_id, work_dir / build_id)
    state, excluded = _build_state(files, source)
    if source == LEGACY_SOURCE:
        positions = "none in the legacy layout: every store starts with its sitemap"
    else:
        positions = restore_positions(store, build_id, files["catalogue.parquet"], state)
    record: dict[str, Any] = {
        "source": source,
        "files": {
            n: {
                "key": LEGACY_KEYS[n] if source == LEGACY_SOURCE else f"{source}/{n}",
                "size_bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
            for n, p in files.items()
        },
        "rows": len(state.rows),
        "stores": len({r.store for r in state.rows}),
        "rows_per_store": dict(sorted(Counter(r.store for r in state.rows).items())),
        "index_rows": len(state.rows) + sum(excluded.values()),
        "excluded_non_public": excluded,
        "crawl_positions": positions,
    }
    return record, state


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--bucket")
    where.add_argument("--local-store", type=Path)
    ap.add_argument("--work-dir", required=True, type=Path)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--out", type=Path)
    what.add_argument("--plan", action="store_true", help="metadata only: cache key and bytes to read")
    a = ap.parse_args(argv)
    inner: rs.BuildStore = (
        rs.GcsBuildStore(a.bucket) if a.bucket else rs.LocalBuildStore(a.local_store)
    )
    store = rs.ReadOnlyStore(inner)
    try:
        if a.plan:
            lines = "".join(f"{k}={v}\n" for k, v in plan(store, a.work_dir).items())
            print(lines, end="")
            if target := os.environ.get("GITHUB_OUTPUT"):
                with Path(target).open("a", encoding="utf-8") as f:
                    f.write(lines)
            return 0
        record, state = seed_with_fallback(store, a.work_dir)
    except (SeedFromBucketError, rs.StoreError) as exc:
        print(f"refusing to seed: {exc}", file=sys.stderr)
        return 2
    a.out.parent.mkdir(parents=True, exist_ok=True)
    st.write_state(state, a.out)
    (a.out.parent / SOURCE_FILE).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    for name, f in record["files"].items():
        print(f"  {name}: {f['size_bytes']} bytes ({f['key']})")
    print(
        f"seeded {record['rows']} rows, {record['stores']} stores "
        f"from {record['source']} -> {a.out}"
    )
    positions = record["crawl_positions"]
    lost = positions.startswith(("missing", "ignored"))
    print(f"{'::warning::' if lost else ''}crawl positions: {positions}")
    left_out = record["excluded_non_public"]
    print(
        f"left out {sum(left_out.values())} of {record['index_rows']} index rows (non-public, never "
        f"served): {', '.join(f'{k}={v}' for k, v in left_out.items()) or 'none'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
