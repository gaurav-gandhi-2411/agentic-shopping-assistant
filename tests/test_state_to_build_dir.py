"""scripts/ops/state_to_build_dir.py: state -> served index layout, round trip with the seed script.

Hermetic: synthetic rows and random unit vectors in ``tmp_path``; no model, no network.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import make_build_manifest as mbm  # noqa: E402
import seed_state_from_served as seed  # noqa: E402
import state_to_build_dir as sb  # noqa: E402

from src.refresh import state as st  # noqa: E402
from src.retrieval.build_manifest import verify_build_dir, write_manifest  # noqa: E402


def _unit(rng: np.random.Generator, dim: int) -> np.ndarray:
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _state(counts: dict[str, int]) -> st.IndexState:
    rng = np.random.default_rng(42)
    rows = []
    for slug, n in counts.items():
        for i in range(n):
            aid = f"{slug}-{i}"
            row = {
                "article_id": aid,
                "store": slug,
                "search_text": f"kurta {slug} item{i}",
                "pdp_handle": f"{slug}-{i}",
                "price_inr": 500.0 + i,
                "gender": "women",
                "facets": {"colour_group_name": "Black"},
            }
            rows.append(
                st.StateRow(
                    slug, aid, f"h{i}", row, _unit(rng, st.TEXT_DIM), _unit(rng, st.CLIP_DIM)
                )
            )
    return st.IndexState(rows, dict.fromkeys(counts, "ok"), "2026-12-16T00:00:00+00:00", {})


def test_export_round_trips_through_the_seed_script(tmp_path: Path) -> None:
    state = _state({"libas": 5, "voylla": 3})
    out = tmp_path / "build"
    counts = sb.export_build_dir(state, out)
    assert counts == {"libas": 5, "voylla": 3}
    back = seed.build_seed(
        out / "catalogue.parquet",
        out / "dense.faiss",
        out / "dense_article_ids.npy",
        out / "clip.faiss",
        out / "clip_article_ids.npy",
    )
    assert [r.article_id for r in back.rows] == [r.article_id for r in state.rows]
    np.testing.assert_allclose(
        np.stack([r.text_vec for r in back.rows]), np.stack([r.text_vec for r in state.rows])
    )
    np.testing.assert_allclose(
        np.stack([r.clip_vec for r in back.rows]), np.stack([r.clip_vec for r in state.rows])
    )
    assert back.rows[0].row["pdp_handle"] == "libas-0"


def test_exported_dir_gets_a_manifest_the_loader_verifier_accepts(tmp_path: Path) -> None:
    out = tmp_path / "build"
    sb.export_build_dir(_state({"libas": 4, "voylla": 2}), out)
    manifest = mbm.make_manifest(
        out,
        build_id="20261216T020000Z",
        git_sha="deadbeef",
        built_at=datetime(2026, 12, 16, 2, 0, tzinfo=timezone.utc),
        previous=None,
    )
    assert manifest.total_items == 6
    write_manifest(out, manifest)
    verify_build_dir(out, manifest)


def test_empty_state_and_non_empty_target_are_refused(tmp_path: Path) -> None:
    with pytest.raises(sb.ExportError, match="no rows"):
        sb.export_build_dir(st.IndexState(), tmp_path / "a")
    target = tmp_path / "b"
    target.mkdir()
    (target / "x").write_text("theirs")
    with pytest.raises(sb.ExportError, match="not empty"):
        sb.export_build_dir(_state({"libas": 2}), target)
    assert (target / "x").read_text() == "theirs"


def test_the_same_article_id_in_two_stores_is_refused(tmp_path: Path) -> None:
    # The serving loaders key on article_id alone (hybrid_search.py: catalogue_df.set_index
    # ("article_id"); sparse_search.py: _id_to_pos = {aid: i}), so a cross-store collision would make
    # one store's product shadow the other's. Both rows are distinct (store, article_id) pairs.
    state = _state({"libas": 2, "voylla": 2})
    clash = state.rows[0].article_id
    state.rows[2].article_id = clash
    state.rows[2].row["article_id"] = clash
    assert state.rows[0].store != state.rows[2].store
    with pytest.raises(sb.ExportError, match="across stores"):
        sb.export_build_dir(state, tmp_path / "x")
    assert not (tmp_path / "x").exists()


def test_duplicate_rows_and_wrong_dims_are_refused(tmp_path: Path) -> None:
    dup = _state({"libas": 2})
    dup.rows.append(dup.rows[0])
    with pytest.raises(sb.ExportError, match="duplicate"):
        sb.export_build_dir(dup, tmp_path / "a")
    bad = _state({"libas": 2})
    bad.rows[1].text_vec = bad.rows[1].text_vec[:10]
    with pytest.raises((sb.ExportError, ValueError)):
        sb.export_build_dir(bad, tmp_path / "b")
    missing = _state({"libas": 2})
    missing.rows[0].row.pop("search_text")
    with pytest.raises(sb.ExportError, match="search_text"):
        sb.export_build_dir(missing, tmp_path / "c")


def test_cli_exit_codes(tmp_path: Path) -> None:
    path = tmp_path / "s.npz"
    st.write_state(_state({"libas": 3}), path)
    assert sb.main(["--state", str(path), "--out-dir", str(tmp_path / "o")]) == 0
    assert sb.main(["--state", str(path), "--out-dir", str(tmp_path / "o")]) == 2  # not empty now
    assert (
        sb.main(["--state", str(tmp_path / "missing.npz"), "--out-dir", str(tmp_path / "p")]) == 2
    )
