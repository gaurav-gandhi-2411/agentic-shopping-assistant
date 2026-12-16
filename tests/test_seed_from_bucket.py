"""scripts/ops/seed_from_bucket.py: previous state from the newest published build, read-only.

Hermetic: a LocalBuildStore under ``tmp_path`` holding a tiny build (real FAISS files, real manifest).
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import make_build_manifest as mbm  # noqa: E402
import refresh_store as rs  # noqa: E402
import seed_from_bucket as sfb  # noqa: E402
import state_to_build_dir as sb  # noqa: E402

from src.refresh import state as st  # noqa: E402
from src.retrieval.build_manifest import write_manifest  # noqa: E402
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
