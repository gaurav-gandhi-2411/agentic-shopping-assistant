"""scripts/ops/compare_served_vs_state.py on a tiny synthetic catalogue and state. Hermetic."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import compare_served_vs_state as cmp  # noqa: E402

from src.refresh import state as st  # noqa: E402


def _row(slug: str, aid: str, price: float) -> st.StateRow:
    return st.StateRow(slug, aid, "h", {"prod_name": f"P{aid}", "pdp_handle": f"h{aid}", "price_inr": price},
                       np.zeros(st.TEXT_DIM, np.float32), np.zeros(st.CLIP_DIM, np.float32))


def test_join_new_gone_price_and_partial_stores_are_reported(tmp_path: Path) -> None:
    served = pd.DataFrame({
        "article_id": ["1", "2", "3", "9", "7"], "prod_name": list("abcde"),
        "pdp_handle": ["h1", "h2", "h3", "h9", "h7"], "price_inr": [100.0, 200.0, 300.0, 50.0, 10.0],
        "store": ["libas", "libas", "libas", "libas", "myntra"],  # myntra is not public: dropped
    })
    served.to_parquet(tmp_path / "cat.parquet")
    state = st.IndexState(
        rows=[_row("libas", "1", 100.0), _row("libas", "2", 220.0), _row("libas", "4", 5.0)],
        store_meta={"libas": {"crawl": "complete", "handles": {"h1": ["1", ""], "h2": ["2", ""], "h4": ["4", ""],
                                                                 "h9": ["9", ""]}}},
    )
    st.write_state(state, tmp_path / "s.npz")
    table, gone, new, meta = cmp.compare(tmp_path / "cat.parquet", [tmp_path / "s.npz"])
    r = table[table["store"] == "libas"].iloc[0]
    assert (r["served"], r["dry_kept"], r["matched"], r["new"], r["gone"]) == (4, 3, 2, 1, 2)
    assert r["price_changed"] == 1 and r["median_rel_change"] == 0.1
    assert r["gone_handle_still_listed"] == 1  # id 9 is gone from the build but its handle is still listed
    assert meta["served_public_rows"] == 4 and set(gone["path"]) == {"/products/h3", "/products/h9"}
    assert list(new["path"]) == ["/products/h4"]
    assert table[table["store"] == "snitch"].iloc[0]["crawl"] == "no rows"
    text = cmp.to_markdown(table, gone, new, meta)
    assert "seed 42" in text and "/products/h4" in text
