"""The state records which embedder produced each row; a fake-embedder row can never be published.

Hermetic: tiny synthetic states in ``tmp_path``, stub embedders, no model, no network.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import incremental_build as ib  # noqa: E402
import state_to_build_dir as sb  # noqa: E402

from src.refresh import state as st  # noqa: E402


def _row(slug: str, i: int, emb: str, h: str = "hash") -> st.StateRow:
    v = np.ones(st.TEXT_DIM, np.float32) / np.sqrt(st.TEXT_DIM)
    c = np.ones(st.CLIP_DIM, np.float32) / np.sqrt(st.CLIP_DIM)
    row = {"article_id": f"{slug}-{i}", "store": slug, "search_text": f"kurta {i}"}
    return st.StateRow(slug, f"{slug}-{i}", h, row, v, c, embedder=emb)


def _state(*rows: st.StateRow, model: str = "") -> st.IndexState:
    return st.IndexState(list(rows), {"libas": "ok"}, "2026-12-17T00:00:00Z", {}, embedder_model=model)


def test_marker_and_model_round_trip_through_the_file(tmp_path: Path) -> None:
    path = tmp_path / "s.npz"
    st.write_state(_state(_row("libas", 0, "real"), _row("libas", 1, "seed", st.SEED_CONTENT_HASH), model="minilm+clip"), path)
    back = st.read_state(path)
    assert [r.embedder for r in back.rows] == ["real", "seed"] and back.embedder_model == "minilm+clip"


def test_a_state_file_without_markers_reads_as_unknown(tmp_path: Path) -> None:
    path = tmp_path / "old.npz"
    st.write_state(_state(_row("libas", 0, "real")), path)
    # rewrite the file the way a pre-marker writer would have: no ``embedder`` array, old checksum
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files if k not in ("header", "embedder")}
        header = json.loads(str(z["header"]))
    header["checksum"] = st._checksum(arrays)  # noqa: SLF001
    header.pop("embedder_model", None)
    np.savez_compressed(path, header=np.array(json.dumps(header)), **arrays)
    assert [r.embedder for r in st.read_state(path).rows] == ["unknown"]


def test_publish_blockers_rules() -> None:
    assert st.publish_blockers(_state(_row("a", 0, "real"), _row("a", 1, "seed"))) == []
    # legacy seed (no marker) is recognised by its content hash
    assert st.publish_blockers(_state(_row("a", 0, "unknown", st.SEED_CONTENT_HASH))) == []
    fake = st.publish_blockers(_state(_row("a", 0, "fake")))
    assert len(fake) == 1 and "fake" in fake[0]
    missing = st.publish_blockers(_state(_row("a", 0, "unknown", "h")))
    assert len(missing) == 1 and "no embedder marker" in missing[0]


class _RealStub:
    kind, model = "real", "stub-real"

    def embed_text(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), st.TEXT_DIM), np.float32)

    def embed_clip_text(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), st.CLIP_DIM), np.float32)


def _fetch_summary(tmp_path: Path) -> tuple[Path, Path]:
    f = tmp_path / "fetch.json"
    f.write_text(json.dumps({"stores": []}), encoding="utf-8")
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    return f, raw


def _build(tmp_path: Path, prev: Path | None, *flags: str, monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setattr(ib, "RealEmbedder", _RealStub)
    fetch, raw = _fetch_summary(tmp_path)
    argv = [
        "--fetch-summary", str(fetch), "--raw-dir", str(raw),
        "--state-out", str(tmp_path / "out" / "state.npz"),
        "--report-json", str(tmp_path / "r.json"), "--report-md", str(tmp_path / "r.md"),
        "--embedder", "real", *flags,
    ]  # fmt: skip
    if prev:
        argv += ["--state-in", str(prev)]
    return ib.main(argv)


def test_fake_previous_state_plus_real_run_is_refused_when_publishing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    prev = tmp_path / "prev.npz"
    st.write_state(_state(_row("libas", 0, "fake")), prev)
    assert _build(tmp_path, prev, "--require-publishable", monkeypatch=monkeypatch) == 2
    assert "fake" in capsys.readouterr().err
    assert not (tmp_path / "out" / "state.npz").exists()  # nothing was built
    # the same inputs are fine for a plain dry run: the rule is about what may be published
    assert _build(tmp_path, prev, monkeypatch=monkeypatch) == 0


def test_unmarked_non_seed_previous_state_is_refused_when_publishing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prev = tmp_path / "prev.npz"
    st.write_state(_state(_row("libas", 0, "unknown", "h")), prev)
    assert _build(tmp_path, prev, "--require-publishable", monkeypatch=monkeypatch) == 2


def test_seed_previous_state_is_allowed_when_publishing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prev = tmp_path / "prev.npz"
    st.write_state(_state(_row("libas", 0, "seed", st.SEED_CONTENT_HASH)), prev)
    assert _build(tmp_path, prev, "--require-publishable", monkeypatch=monkeypatch) == 0
    assert [r.embedder for r in st.read_state(tmp_path / "out" / "state.npz").rows] == ["seed"]


def test_a_fake_current_embedder_is_refused_when_publishing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fetch, raw = _fetch_summary(tmp_path)
    rc = ib.main(
        ["--fetch-summary", str(fetch), "--raw-dir", str(raw), "--state-out", str(tmp_path / "o.npz"),
         "--report-json", str(tmp_path / "r.json"), "--report-md", str(tmp_path / "r.md"),
         "--embedder", "fake", "--require-publishable"]
    )  # fmt: skip
    assert rc == 2


def test_new_rows_are_marked_by_the_embedder_that_made_them_and_reused_vectors_keep_theirs() -> None:
    from src.refresh import incremental as inc

    seed_row = _row("libas", 1, "seed", st.SEED_CONTENT_HASH)
    seed_row.article_id = "1"
    seed_row.row.update(article_id="1", search_text="same text")
    prev = _state(seed_row)

    def product(i: int) -> dict[str, Any]:
        stock = [{"price": "10", "available": True}]
        return {"id": i, "title": f"p{i}", "body_html": "Soft", "variants": stock}

    feed = inc.FeedStore("libas", inc.OK, loader=lambda: [product(1), product(2)])

    def prepare(slug: str, products: list[dict]) -> list[dict[str, Any]]:
        text = {1: "same text", 2: "brand new text"}
        return [
            {"article_id": str(p["id"]), "store": slug, "search_text": text[p["id"]]} for p in products
        ]

    res = inc.build_incremental([feed], prev, prepare, _RealStub())
    marks = {r.article_id: r.embedder for r in res.state.rows}
    assert marks == {"1": "seed", "2": "real"}  # id 1 reused the seed vectors, id 2 is fresh
    assert res.state.embedder_model == "stub-real"


def test_state_to_build_dir_refuses_a_fake_row_when_publishing(tmp_path: Path) -> None:
    path = tmp_path / "s.npz"
    st.write_state(_state(_row("libas", 0, "real"), _row("libas", 1, "fake")), path)
    assert sb.main(["--state", str(path), "--out-dir", str(tmp_path / "a"), "--require-publishable"]) == 2
    assert not (tmp_path / "a").exists()
    assert sb.main(["--state", str(path), "--out-dir", str(tmp_path / "b")]) == 0  # dry-run export ok
