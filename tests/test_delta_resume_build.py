"""A build that follows a failed one: restored raw pages are built even when this run fetched nothing."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
sys.path.insert(0, str(Path(__file__).parent))
from incremental_build import load_feeds  # noqa: E402
from test_delta_fetch import _Emb, _prepare, _prod  # noqa: E402

from src.refresh import incremental as inc  # noqa: E402
from src.refresh import state as st  # noqa: E402


def test_restored_raw_pages_are_built_for_a_store_that_made_no_new_progress(tmp_path: Path) -> None:
    # run 1: fetched 3 products, the build died. run 2: restores that raw dir, then the store 429s
    # at once (no new progress, cursor from run 1 kept) - the 3 products must still become rows.
    products = [{**_prod(i), "handle": f"h{i}"} for i in (1, 2, 3)]
    (tmp_path / "libas__p0001.json.gz").write_bytes(
        gzip.compress(json.dumps({"products": products}).encode())
    )
    (tmp_path / "libas__sitemap.json.gz").write_bytes(
        gzip.compress(json.dumps({"handles": ["h1", "h2", "h3"]}).encode())
    )
    kids = [{"path": "/s.xml", "verdict": "ok", "status": 200, "parsed": True, "handles": 3}]
    meta = {"crawl": "partial", "next_page": 2, "handles": {f"h{i}": [str(i), "t"] for i in (1, 2, 3)}}
    summary = {"stores": [{"slug": "libas", "status": "partial", "items": 0, "meta": meta,
                           "sitemap_complete": True, "sitemap_children": kids,
                           "detail": "HTTP 429; no new progress, cursor kept"}]}
    feeds = load_feeds(summary, tmp_path)
    res = inc.build_incremental(feeds, st.IndexState(), _prepare, _Emb())
    assert res.report["stores"][0]["new"] == 3 and len(res.state.rows) == 3
    assert res.state.store_meta["libas"]["next_page"] == 2
