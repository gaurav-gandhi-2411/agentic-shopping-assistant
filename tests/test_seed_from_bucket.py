"""scripts/ops/seed_from_bucket.py: previous state from the newest published build, read-only.

Hermetic: a LocalBuildStore under ``tmp_path`` holding a tiny build (real FAISS files, real manifest).
"""

from __future__ import annotations

import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import make_build_manifest as mbm  # noqa: E402
import refresh_store as rs  # noqa: E402
import seed_from_bucket as sfb  # noqa: E402
import state_to_build_dir as sb  # noqa: E402

from src.refresh import state as st  # noqa: E402
from src.retrieval import index_store  # noqa: E402
from src.retrieval.build_manifest import write_manifest  # noqa: E402
from src.retrieval.snapshot import public_catalogue  # noqa: E402
from tests.test_index_store_gcs import _GCSPatch  # noqa: E402
from tests.test_state_to_build_dir import _state  # noqa: E402

BUILD_ID = "20261215T020000Z"


def _publish(root: Path, build_id: str = BUILD_ID, counts: dict[str, int] | None = None) -> None:
    """Export a state, give it a manifest and create-only publish it into the local store."""
    src = root.parent / f"src-{build_id}"
    sb.export_build_dir(_state(counts or {"libas": 4, "voylla": 3}), src)
    manifest = mbm.make_manifest(
        src,
        build_id=build_id,
        git_sha="deadbeef",
        built_at=datetime.now(timezone.utc),
        previous=None,
    )
    write_manifest(src, manifest)
    rs.LocalBuildStore(root).create_build(src, build_id)


def _store(root: Path) -> rs.BuildStore:
    return rs.ReadOnlyStore(rs.LocalBuildStore(root))


def test_seed_reads_the_newest_build_and_matches_its_rows_and_vectors(tmp_path: Path) -> None:
    root = tmp_path / "bucket"
    _publish(root, "20261214T020000Z", {"libas": 2})
    _publish(root, BUILD_ID)
    build_id, state = sfb.seed_from_store(_store(root), tmp_path / "dl")
    assert build_id == BUILD_ID and len(state.rows) == 7
    want = _state({"libas": 4, "voylla": 3})
    np.testing.assert_allclose(state.rows[0].text_vec, want.rows[0].text_vec)
    assert {r.content_hash for r in state.rows} == {st.SEED_CONTENT_HASH}


def test_a_half_published_newest_build_is_skipped(tmp_path: Path) -> None:
    root = tmp_path / "bucket"
    _publish(root)
    stray = root / "builds" / "20261216T020000Z"
    stray.mkdir(parents=True)
    (stray / "dense.faiss").write_bytes(b"partial")
    assert sfb.newest_build_with_manifest(_store(root)) == BUILD_ID


def test_empty_bucket_and_a_tampered_file_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(sfb.SeedFromBucketError, match="no build"):
        sfb.seed_from_store(_store(tmp_path / "empty"), tmp_path / "dl0")
    root = tmp_path / "bucket"
    _publish(root)
    victim = root / "builds" / BUILD_ID / "dense.faiss"
    victim.write_bytes(victim.read_bytes()[:-4] + b"\0\0\0\0")
    with pytest.raises(sfb.SeedFromBucketError, match="does not match the manifest"):
        sfb.seed_from_store(_store(root), tmp_path / "dl1")


def test_a_build_without_clip_files_cannot_seed(tmp_path: Path) -> None:
    root = tmp_path / "bucket"
    _publish(root)
    for n in ("clip.faiss", "clip_article_ids.npy"):
        (root / "builds" / BUILD_ID / n).unlink()
    # the manifest still lists them, so the verified copy fails before any seeding
    with pytest.raises(sfb.SeedFromBucketError):
        sfb.seed_from_store(_store(root), tmp_path / "dl")


def test_cli_writes_the_state_and_never_modifies_the_store(tmp_path: Path) -> None:
    root = tmp_path / "bucket"
    _publish(root)
    before = rs.LocalBuildStore(root).list_objects(BUILD_ID)
    out = tmp_path / "seed" / "index-state.npz"
    assert (
        sfb.main(
            ["--local-store", str(root), "--work-dir", str(tmp_path / "dl"), "--out", str(out)]
        )
        == 0
    )
    assert len(st.read_state(out).rows) == 7
    assert rs.LocalBuildStore(root).list_objects(BUILD_ID) == before
    assert (
        sfb.main(
            [
                "--local-store",
                str(tmp_path / "none"),
                "--work-dir",
                str(tmp_path / "d2"),
                "--out",
                str(tmp_path / "o2.npz"),
            ]
        )
        == 2
    )


# Object names as listed in the prod bucket on 2026-12-26. Written out on purpose, never derived from
# sfb.LEGACY_KEYS: a fixture built from that constant passed while the constant itself was wrong, and
# the first master rehearsal (run 51976786620) then found no catalogue to seed from.
PROD_OBJECTS = {
    "catalogue.parquet": "unified/unified/catalogue.parquet",
    "dense.faiss": "unified/unified/dense.faiss",
    "dense_article_ids.npy": "unified/unified/dense_article_ids.npy",
    "clip.faiss": "unified/clip/unified/clip.faiss",
    "clip_article_ids.npy": "unified/clip/unified/clip_article_ids.npy",
}


def _legacy(root: Path, counts: dict[str, int] | None = None) -> None:
    """Lay the five served files out under the object names prod really has."""
    src = root.parent / "legacy-src"
    sb.export_build_dir(_state(counts or {"libas": 4, "voylla": 3}), src)
    for name, key in PROD_OBJECTS.items():
        dest = root.joinpath(*key.split("/"))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((src / name).read_bytes())


class _DirBlob:
    """One object of a directory-backed fake bucket; records every name that is downloaded."""

    def __init__(self, root: Path, name: str, seen: set[str]) -> None:
        self._root, self.name, self._seen = root, name, seen

    def download_to_filename(self, dest: str) -> None:
        Path(dest).write_bytes((self._root / self.name).read_bytes())
        self._seen.add(self.name)


class _DirBucket:
    def __init__(self, root: Path, seen: set[str]) -> None:
        self._root, self._seen = root, seen

    def blob(self, name: str) -> _DirBlob:
        return _DirBlob(self._root, name, self._seen)

    def list_blobs(self, prefix: str = "") -> list[_DirBlob]:
        names = (p.relative_to(self._root).as_posix() for p in self._root.rglob("*") if p.is_file())
        return [self.blob(n) for n in sorted(names) if n.startswith(prefix)]


def test_the_seed_reads_exactly_the_objects_the_prod_loader_reads(tmp_path: Path) -> None:
    """Prod's INDEX_STORE_URI through the REAL loader and the seed must hit the same five objects."""
    root = tmp_path / "bucket"
    _legacy(root)
    # decoys at the names the seed used before the fix; the bucket really has a root-level clip/ tree
    for key in ("unified/catalogue.parquet", "clip/unified/clip.faiss"):
        decoy = root.joinpath(*key.split("/"))
        decoy.parent.mkdir(parents=True, exist_ok=True)
        decoy.write_bytes(b"decoy")
    seen: set[str] = set()
    client = MagicMock()
    client.bucket.return_value = _DirBucket(root, seen)
    uri = "gs://asa-demo-indices-stylemaitri-prod/unified/"
    with _GCSPatch(client):
        index_store.ensure_index_dir("unified", tmp_path / "processed", uri)
        index_store.download_supplementary_assets(uri, "unified", tmp_path / "repo")
    assert seen == set(sfb.LEGACY_KEYS.values()) == set(PROD_OBJECTS.values())
    record, state = sfb.seed_with_fallback(_store(root), tmp_path / "dl")
    assert {n: f["key"] for n, f in record["files"].items()} == PROD_OBJECTS
    assert len(state.rows) == 7


# The prod index interleaves public stores with these four, which the API hides at load.
MIXED = {
    "myntra": 5,
    "libas": 4,
    "flipkart": 3,
    "voylla": 3,
    "bhasinbrothers": 2,
    "priyaasi": 1,
    "snitch": 6,
}


@pytest.mark.parametrize("source", ["legacy", "build"])
def test_seeded_rows_equal_the_served_rows_per_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """Seed == what the API's own load filter keeps: same counts per store, rows, order, vectors."""
    root = tmp_path / "bucket"
    counts = dict(MIXED)
    if source == "legacy":  # a manifested build can never hold an unregistered store
        counts["not-in-registry"] = 2
        _legacy(root, counts)
        catalogue = root / "unified" / "unified" / "catalogue.parquet"
    else:
        _publish(root, BUILD_ID, counts)
        catalogue = root / "builds" / BUILD_ID / "catalogue.parquet"
    monkeypatch.delenv("INCLUDE_NON_PUBLIC_STORES", raising=False)
    served = public_catalogue(pd.read_parquet(catalogue))
    # the local-development switch must not leak hidden stores into a seed
    monkeypatch.setenv("INCLUDE_NON_PUBLIC_STORES", "1")
    record, state = sfb.seed_with_fallback(_store(root), tmp_path / "dl")

    want = {str(k): int(v) for k, v in served["store"].value_counts().items()}
    assert want == {"libas": 4, "voylla": 3, "snitch": 6}
    assert dict(Counter(r.store for r in state.rows)) == want == record["rows_per_store"]
    assert [r.article_id for r in state.rows] == served["article_id"].tolist()
    vectors = {r.article_id: r for r in _state(counts).rows}
    for r in state.rows:  # dropping rows must not shift a vector onto another product
        np.testing.assert_allclose(r.text_vec, vectors[r.article_id].text_vec)
        np.testing.assert_allclose(r.clip_vec, vectors[r.article_id].clip_vec)
    assert set(state.store_status) == set(want)
    assert record["rows"] == 13 and record["index_rows"] == sum(counts.values())
    assert record["excluded_non_public"] == {k: v for k, v in counts.items() if k not in want}


def test_an_index_without_any_public_store_cannot_seed(tmp_path: Path) -> None:
    root = tmp_path / "bucket"
    _legacy(root, {"myntra": 3, "flipkart": 2})
    with pytest.raises(sfb.SeedFromBucketError, match="no row of a public store"):
        sfb.seed_with_fallback(_store(root), tmp_path / "dl")


def test_no_build_falls_back_to_the_legacy_served_layout_and_records_it(tmp_path: Path) -> None:
    root = tmp_path / "bucket"
    _legacy(root)
    record, state = sfb.seed_with_fallback(_store(root), tmp_path / "dl")
    assert record["source"] == "legacy-served" and len(state.rows) == 7
    assert record["rows"] == 7 and record["stores"] == 2
    assert set(record["files"]) == set(sfb.LEGACY_KEYS)
    cat = root / "unified" / "unified" / "catalogue.parquet"
    assert record["files"]["catalogue.parquet"]["size_bytes"] == cat.stat().st_size
    assert record["files"]["clip.faiss"]["key"] == "unified/clip/unified/clip.faiss"
    assert {r.content_hash for r in state.rows} == {st.SEED_CONTENT_HASH}


def test_a_manifested_build_wins_over_the_legacy_layout(tmp_path: Path) -> None:
    root = tmp_path / "bucket"
    _legacy(root, {"libas": 2})
    _publish(root)
    record, state = sfb.seed_with_fallback(_store(root), tmp_path / "dl")
    assert record["source"] == f"builds/{BUILD_ID}" and len(state.rows) == 7


def test_a_broken_build_never_falls_back_to_legacy(tmp_path: Path) -> None:
    root = tmp_path / "bucket"
    _legacy(root)
    _publish(root)
    victim = root / "builds" / BUILD_ID / "dense.faiss"
    victim.write_bytes(victim.read_bytes()[:-4] + b"\0\0\0\0")
    with pytest.raises(sfb.SeedFromBucketError, match="does not match the manifest"):
        sfb.seed_with_fallback(_store(root), tmp_path / "dl")


def test_legacy_misalignment_and_a_missing_file_fail_closed(tmp_path: Path) -> None:
    root = tmp_path / "bucket"
    _legacy(root)
    ids = root / "unified" / "unified" / "dense_article_ids.npy"
    arr = np.load(ids)
    np.save(ids, arr[::-1].copy())  # same rows, different order: vectors would misalign
    with pytest.raises(sfb.SeedFromBucketError, match="does not line up"):
        sfb.seed_with_fallback(_store(root), tmp_path / "dl")
    (root / "unified" / "clip" / "unified" / "clip.faiss").unlink()
    with pytest.raises(sfb.SeedFromBucketError, match="cannot read legacy"):
        sfb.seed_with_fallback(_store(root), tmp_path / "dl2")


def test_legacy_file_size_cap_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "bucket"
    _legacy(root)
    monkeypatch.setattr(sfb, "MAX_FILE_BYTES", 10)
    with pytest.raises(sfb.SeedFromBucketError, match="exceeds"):
        sfb.seed_with_fallback(_store(root), tmp_path / "dl")


def test_cli_legacy_writes_seed_source_json_and_never_writes_the_store(tmp_path: Path) -> None:
    import json

    root = tmp_path / "bucket"
    _legacy(root)
    before = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())
    out = tmp_path / "seed" / "index-state.npz"
    args = ["--local-store", str(root), "--work-dir", str(tmp_path / "dl"), "--out", str(out)]
    assert sfb.main(args) == 0
    rec = json.loads((out.parent / "seed_source.json").read_text(encoding="utf-8"))
    assert rec["source"] == "legacy-served" and rec["rows"] == 7
    assert len(st.read_state(out).rows) == 7
    assert sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()) == before


def test_read_key_refuses_traversal_and_missing_keys(tmp_path: Path) -> None:
    root = tmp_path / "bucket"
    _legacy(root)
    store = _store(root)
    assert store.read_key("unified/unified/dense.faiss", 10**9)
    for bad in ("../x", "unified/../../x", "/etc/passwd", "unified\\dense.faiss", "", "a//b", ".h"):
        with pytest.raises(rs.StoreError, match="plain object key"):
            store.read_key(bad, 10**9)
    with pytest.raises(rs.StoreError, match="not found"):
        store.read_key("unified/nothing.bin", 10**9)


def test_hf_takes_the_legacy_files_only_when_they_match_the_pin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib
    import json

    root, data = tmp_path / "bucket", tmp_path / "data"
    _legacy(root)
    files = []
    for name, key in PROD_OBJECTS.items():
        raw = root.joinpath(*key.split("/")).read_bytes()
        target = data / name
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(raw)
        files.append({"key": key, "path": name, "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
    monkeypatch.setattr(sfb.eval_index, "DATA", data)
    monkeypatch.setattr(sfb.eval_index, "load_pin", lambda: {"repo": "o/ds", "files": files})
    made: list[str] = []

    class Copy(rs.HfBuildStore):
        def __init__(self, repo: str, legacy: dict[str, Path]) -> None:
            made.append(repo)
            super().__init__(repo, legacy, api=object())
            self._sizes = {key: 1 for key in legacy}

    monkeypatch.setattr(sfb.rs, "HfBuildStore", Copy)
    out = tmp_path / "seed" / "index-state.npz"
    args = ["--hf", "--work-dir", str(tmp_path / "dl"), "--out", str(out)]
    assert sfb.main(args) == 0 and made == ["o/ds"]
    assert json.loads((out.parent / "seed_source.json").read_text(encoding="utf-8"))["source"] == "legacy-served"
    (data / "clip.faiss").write_bytes(b"other")
    out.unlink()
    assert sfb.main(args) == 2 and made == ["o/ds"] and not out.exists()
