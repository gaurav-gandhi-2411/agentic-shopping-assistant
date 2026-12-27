"""scripts/ops/check_build_usable.py: the rollout preflight (verifier MED-2).

A build that carries a ``customTime`` on ANY object is on the lifecycle rule's delete path and must
never be pinned by a new revision. Hermetic: a per-object fake GCS client and a local store.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import _fake_gcs as fg  # noqa: E402
import check_build_usable as cbu  # noqa: E402
import refresh_store as rs  # noqa: E402

B = "20261120T020000Z"
WHEN = datetime(2026, 11, 21, 3, 0, tzinfo=timezone.utc)


def _gcs(manifest: bool = True) -> tuple[rs.GcsBuildStore, fg.FakeBucket]:
    client = fg.FakeClient()
    bucket = client.b
    bucket.put(B, "catalogue.parquet")
    bucket.put(B, "dense.faiss")
    if manifest:
        bucket.put(B, rs.MANIFEST_NAME)
    return rs.GcsBuildStore("bkt", client=client), bucket


def test_an_unmarked_complete_build_passes() -> None:
    store, _ = _gcs()
    assert cbu.problems(store, B) == []
    assert cbu.main(["--bucket", "bkt", "--build-id", B], store=store) == cbu.EXIT_OK


@pytest.mark.parametrize("which", [0, 1, 2])
def test_customtime_on_any_single_object_refuses_the_build(which: int) -> None:
    store, bucket = _gcs()
    victim = sorted(bucket.objects)[which]
    bucket.custom_times[victim] = WHEN  # only ONE object marked (partial marking, or a lone object)
    assert store.custom_time_of(B) is None  # the retention helper would read this as "unmarked"
    assert any("customTime" in p for p in cbu.problems(store, B))
    assert cbu.main(["--bucket", "bkt", "--build-id", B], store=store) == cbu.EXIT_REFUSED


def test_fully_marked_build_is_refused() -> None:
    store, _ = _gcs()
    store.set_custom_time(B, WHEN)
    assert cbu.main(["--bucket", "bkt", "--build-id", B], store=store) == cbu.EXIT_REFUSED


def test_a_build_without_a_manifest_is_refused() -> None:
    store, _ = _gcs(manifest=False)
    assert any(rs.MANIFEST_NAME in p for p in cbu.problems(store, B))
    assert cbu.main(["--bucket", "bkt", "--build-id", B], store=store) == cbu.EXIT_REFUSED


def test_a_missing_build_is_refused() -> None:
    client = fg.FakeClient()
    store = rs.GcsBuildStore("bkt", client=client)
    assert cbu.main(["--bucket", "bkt", "--build-id", B], store=store) == cbu.EXIT_REFUSED


def test_a_store_read_error_is_refused_non_zero(capsys: pytest.CaptureFixture[str]) -> None:
    store, bucket = _gcs()
    bucket.fail_reads = True
    rc = cbu.main(["--bucket", "bkt", "--build-id", B], store=store)
    assert rc not in (cbu.EXIT_OK,)
    err = capsys.readouterr()
    assert "::error::" in err.out + err.err and "storage.objects.list" not in err.out + err.err


def test_a_malformed_build_id_is_refused_before_any_read(tmp_path: Path) -> None:
    store = rs.LocalBuildStore(tmp_path)
    for bad in ("../x", "2026", "20261120T020000z", ""):
        assert cbu.main(["--bucket", "bkt", "--build-id", bad], store=store) != cbu.EXIT_OK


def test_local_store_marked_and_unmarked(tmp_path: Path) -> None:
    store = rs.LocalBuildStore(tmp_path / "bucket")
    src = tmp_path / "src"
    src.mkdir()
    (src / "dense.faiss").write_bytes(b"x")
    (src / rs.MANIFEST_NAME).write_text("{}", encoding="utf-8")
    store.create_build(src, B)
    assert cbu.problems(store, B) == []
    store.set_custom_time(B, WHEN)
    assert cbu.problems(store, B) != []
