"""scripts/ops/seed_state_from_served.py on a tiny synthetic served index. Hermetic (tmp_path)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

faiss = pytest.importorskip("faiss")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import seed_state_from_served as seed  # noqa: E402

from src.refresh import state as st  # noqa: E402


def _served(tmp: Path, n: int = 5, ids_swap: bool = False, clip_n: int | None = None) -> list[Path]:
    rng = np.random.default_rng(42)
    ids = [str(100 + i) for i in range(n)]
    cat = pd.DataFrame(
        {
            "article_id": ids,
            "store": ["Libas", "libas", "voylla", "voylla", "myntra"][:n],
            "pdp_handle": [f"h{i}" for i in range(n)],
            "prod_name": [f"P{i}" for i in range(n)],
            "facets": [{"colour": "red"} if i % 2 else None for i in range(n)],
            "price_inr": np.arange(n, dtype=np.float64),
        }
    )
    d = faiss.IndexFlatIP(st.TEXT_DIM)
    d.add(rng.random((n, st.TEXT_DIM), dtype=np.float32))
    c = faiss.IndexFlatIP(st.CLIP_DIM)
    c.add(rng.random((clip_n or n, st.CLIP_DIM), dtype=np.float32))
    paths = [
        tmp / x
        for x in ("cat.parquet", "dense.faiss", "dense_ids.npy", "clip.faiss", "clip_ids.npy")
    ]
    cat.to_parquet(paths[0])
    faiss.write_index(d, str(paths[1]))
    np.save(paths[2], np.array(ids[::-1] if ids_swap else ids))
    faiss.write_index(c, str(paths[3]))
    np.save(paths[4], np.array(ids))
    return paths


def test_seed_keeps_rows_vectors_handles_and_store_case(tmp_path: Path) -> None:
    paths = _served(tmp_path)
    state = seed.build_seed(*paths)
    assert [r.article_id for r in state.rows] == [str(100 + i) for i in range(5)]
    assert {r.store for r in state.rows} == {"libas", "voylla", "myntra"}  # lower-cased
    assert state.rows[3].row["pdp_handle"] == "h3" and state.rows[1].row["facets"] == {
        "colour": "red"
    }
    d = faiss.read_index(str(paths[1]))
    assert np.array_equal(state.rows[2].text_vec, d.reconstruct(2))  # same row, same vector
    assert state.rows[0].content_hash == seed.SEED_HASH and state.built_at == "served-seed"


def test_seed_round_trips_through_the_state_file(tmp_path: Path) -> None:
    state = seed.build_seed(*_served(tmp_path))
    out = tmp_path / "out" / "index-state.npz"
    st.write_state(state, out)
    back = st.read_state(out)
    assert len(back.rows) == 5 and back.rows[4].row["pdp_handle"] == "h4"


@pytest.mark.parametrize("kw", [{"clip_n": 4}, {"ids_swap": True}])
def test_misaligned_pieces_fail_loudly(tmp_path: Path, kw: dict) -> None:
    with pytest.raises(seed.SeedError):
        seed.build_seed(*_served(tmp_path, **kw))


def test_cli_exit_codes_and_read_only_guard(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    paths = _served(tmp_path / "served") if (tmp_path / "served").mkdir() is None else []
    flags = []
    for name, p in zip(
        ("catalogue", "dense-index", "dense-ids", "clip-index", "clip-ids"), paths, strict=True
    ):
        flags += [f"--{name}", str(p)]
    assert (
        seed.main([*flags, "--out", str(tmp_path / "served" / "x.npz")]) == 2
    )  # inside served dir
    assert seed.main([*flags, "--out", str(tmp_path / "seed" / "s.npz")]) == 0
    assert (tmp_path / "seed" / "s.npz").exists()
    bad = _served(tmp_path / "bad") if (tmp_path / "bad").mkdir() is None else []
    np.save(bad[2], np.array(["1", "2"]))  # id file with the wrong length
    flags2 = []
    for name, p in zip(
        ("catalogue", "dense-index", "dense-ids", "clip-index", "clip-ids"), bad, strict=True
    ):
        flags2 += [f"--{name}", str(p)]
    assert seed.main([*flags2, "--out", str(tmp_path / "seed2" / "s.npz")]) == 2
    assert not (tmp_path / "seed2" / "s.npz").exists()
