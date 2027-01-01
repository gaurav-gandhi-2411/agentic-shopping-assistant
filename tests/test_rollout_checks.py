"""scripts/ops/rollout_checks.py: pre-rollout preflight.

Hermetic: local directory store, JSON fixtures; nothing touches gcloud or a bucket.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import refresh_store as rs  # noqa: E402
import rollout_checks as rc  # noqa: E402

PREV = "20261115T020000Z"


def _build(tmp_path: Path, store: rs.LocalBuildStore, build_id: str = PREV) -> Path:
    src = tmp_path / f"src-{build_id}"
    src.mkdir()
    (src / "dense.faiss").write_bytes(b"12345")
    (src / "catalogue.parquet").write_bytes(b"123")
    manifest = {
        "files": [
            {"name": "dense.faiss", "sha256": "0" * 64, "size_bytes": 5},
            {"name": "catalogue.parquet", "sha256": "0" * 64, "size_bytes": 3},
        ]
    }
    (src / rs.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    store.create_build(src, build_id)
    return store.root / "builds" / build_id


@pytest.fixture()
def store(tmp_path: Path) -> rs.LocalBuildStore:
    return rs.LocalBuildStore(tmp_path / "bucket")


# --- preflight -----------------------------------------------------------------------------


def test_preflight_ok_when_the_previous_build_is_complete(
    tmp_path: Path, store: rs.LocalBuildStore
) -> None:
    _build(tmp_path, store)
    assert rc.preflight_problem(PREV, store) is None


def test_preflight_ok_for_a_legacy_previous_revision(store: rs.LocalBuildStore) -> None:
    assert rc.preflight_problem(None, store) is None  # unified/ is never touched by retention


def test_preflight_refuses_when_the_previous_build_was_deleted(store: rs.LocalBuildStore) -> None:
    assert "gone" in (rc.preflight_problem(PREV, store) or "")


def test_preflight_refuses_a_missing_or_resized_file(
    tmp_path: Path, store: rs.LocalBuildStore
) -> None:
    bdir = _build(tmp_path, store)
    (bdir / "dense.faiss").write_bytes(b"1234")  # one byte short
    assert "dense.faiss" in (rc.preflight_problem(PREV, store) or "")
    (bdir / "dense.faiss").unlink()
    assert "dense.faiss" in (rc.preflight_problem(PREV, store) or "")


def test_preflight_refuses_an_unreadable_manifest_and_a_malformed_pin(
    tmp_path: Path, store: rs.LocalBuildStore
) -> None:
    bdir = _build(tmp_path, store)
    (bdir / rs.MANIFEST_NAME).write_text("{nope", encoding="utf-8")
    assert "unreadable manifest" in (rc.preflight_problem(PREV, store) or "")
    assert "malformed" in (rc.preflight_problem("<invalid>", store) or "")


def test_preflight_lists_the_bucket_but_reads_the_manifest_from_the_copy(
    tmp_path: Path, store: rs.LocalBuildStore
) -> None:
    bdir = _build(tmp_path, store)
    (tmp_path / "b").mkdir()
    copy = rs.LocalBuildStore(tmp_path / "copy")
    _build(tmp_path / "b", copy)
    (bdir / rs.MANIFEST_NAME).write_text("{nope", encoding="utf-8")  # must not be read
    assert rc.preflight_problem(PREV, store, copy) is None
    (bdir / "dense.faiss").unlink()
    assert "dense.faiss" in (rc.preflight_problem(PREV, store, copy) or "")
    assert "cannot read" in (rc.preflight_problem(PREV, store, rs.LocalBuildStore(tmp_path / "none")) or "")


def test_revision_pin_reads_the_env_and_flags_garbage() -> None:
    def rev(env: list[dict[str, Any]]) -> dict[str, Any]:
        return {"spec": {"containers": [{"env": env}]}}

    assert rc.revision_pin(rev([{"name": "INDEX_BUILD_ID", "value": PREV}])) == PREV
    assert rc.revision_pin(rev([{"name": "X", "value": "1"}])) is None
    assert rc.revision_pin(rev([{"name": "INDEX_BUILD_ID", "value": "../x"}])) == "<invalid>"
    with pytest.raises(rc.CheckInputError):
        rc.revision_pin({})
