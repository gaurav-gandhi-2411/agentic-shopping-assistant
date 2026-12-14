"""ASA_EVAL_INDEX_DIR: explicit, read-only index path for the live grounding eval. No network."""

from __future__ import annotations

from pathlib import Path

import pytest

from evals.grounding import run as harness

ENV = harness.EVAL_INDEX_ENV


def _make_index(root: Path, skip: str | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for name in harness.REQUIRED_INDEX_FILES:
        if name != skip:
            (root / name).write_bytes(b"x")
    return root


def test_unset_is_none_offline_and_loud_when_live() -> None:
    assert harness.resolve_eval_index_dir(required=False, env={}) is None
    with pytest.raises(SystemExit, match=ENV):
        harness.resolve_eval_index_dir(required=True, env={})
    with pytest.raises(SystemExit, match=ENV):
        harness.resolve_eval_index_dir(required=True, env={ENV: "  "})


def test_valid_index_resolves(tmp_path: Path) -> None:
    idx = _make_index(tmp_path / "idx")
    assert harness.resolve_eval_index_dir(required=True, env={ENV: str(idx)}) == idx.resolve()


@pytest.mark.parametrize("missing", harness.REQUIRED_INDEX_FILES)
def test_missing_required_file_exits(tmp_path: Path, missing: str) -> None:
    idx = _make_index(tmp_path / "idx", skip=missing)
    with pytest.raises(SystemExit, match=missing):
        harness.resolve_eval_index_dir(required=False, env={ENV: str(idx)})


def test_relative_and_nonexistent_paths_exit(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="absolute"):
        harness.resolve_eval_index_dir(required=False, env={ENV: "data/processed/unified"})
    with pytest.raises(SystemExit, match="not a directory"):
        harness.resolve_eval_index_dir(required=False, env={ENV: str(tmp_path / "nope")})


def test_writable_root_inside_index_is_refused(tmp_path: Path) -> None:
    idx = _make_index(tmp_path / "idx")
    ok = {"scratch": tmp_path / "scratch", "out_dir": tmp_path / "reports"}
    harness.assert_not_under_index(idx, ok)  # siblings are fine
    with pytest.raises(SystemExit, match="inside the read-only index"):
        harness.assert_not_under_index(idx, {**ok, "TEMP": idx / "tmp"})
    with pytest.raises(SystemExit, match="inside the read-only index"):
        harness.assert_not_under_index(idx, {"scratch": idx})
