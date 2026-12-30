"""delta_fetch: page-cap fallback to the sitemap, error detail, fetch-state, raw numbering, state v3.

Scaled down (page size 10, cap 100 items) so the shape of the libas case runs fast: the page crawl
errors at page 11 (the real one at page ~101) and the sitemap lists more handles than the feed
served. Hermetic: fake HTTP, no network.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import delta_fetch as df  # noqa: E402
import refresh_feed as rf  # noqa: E402
from incremental_build import load_pages_latest  # noqa: E402

from src.config.store_registry import STORE_REGISTRY  # noqa: E402
from src.refresh import state as st  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from test_delta_fetch import (  # noqa: E402
    DOM,
    REC,
    ROBOTS,
    Net,
    fetcher,
    js_product,
    product,
    product_sitemap,
    sitemap_index,
)

PAGE = 10
CAP = 100  # items
TOTAL = 130  # handles the sitemap lists; the feed serves only the first 100


@pytest.fixture(autouse=True)
def small_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rf, "FEED_PAGE_SIZE", PAGE)
    monkeypatch.setattr(df, "PAGE_CAP_ITEMS", CAP)


def capped_site(error: rf.HttpResponse | None = None):  # noqa: ANN201
    error = error or rf.HttpResponse(422, {}, '{"errors":"page is limited"}')

    def handler(url: str) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return ROBOTS
        if "/collections.json" in url:  # a store without collections: the pass ends at once
            return rf.HttpResponse(200, {}, json.dumps({"collections": []}))
        if "/products.json" in url:
            page = int(url.rsplit("page=", 1)[1])
            if page > CAP // PAGE:
                return error
            start = (page - 1) * PAGE
            return rf.HttpResponse(200, {}, json.dumps({"products": [product(start + i + 1) for i in range(PAGE)]}))
        if url.endswith("/sitemap.xml"):
            return rf.HttpResponse(200, {}, sitemap_index("sitemap_products_1.xml"))
        if "sitemap_products_1.xml" in url:
            return rf.HttpResponse(
                200, {}, product_sitemap({f"h{n}": "2026-11-01T00:00:00+00:00" for n in range(1, TOTAL + 1)})
            )
        n = int(url.rsplit("/products/h", 1)[1][: -len(".js")])
        return rf.HttpResponse(200, {}, json.dumps(js_product(n)))

    return handler


def test_page_cap_error_switches_to_the_sitemap_and_finishes_across_runs(tmp_path: Path) -> None:
    net = Net(capped_site())
    # ONE budget of 27 = robots.txt + 11 feed pages (the 11th is the capped one) + 2 sitemap requests + 1
    # collections discovery request + 12 per-product requests
    row1 = df.fetch_store(fetcher(net), REC, None, requests=27, raw_dir=tmp_path)
    assert row1["requests"] == 27
    assert row1["mode"] == "crawl+sitemap" and row1["status"] == df.PARTIAL
    assert "422" in row1["detail"] and "page crawl capped" in row1["detail"]
    assert row1["items"] == CAP + 12 and row1["remaining"] == 18
    assert row1["meta"]["crawl"] == "sitemap" and len(row1["meta"]["handles"]) == CAP + 12
    assert net.count("page=11") == 1  # the capped page was asked once, not hammered

    assert row1["baseline"] == CAP and row1["sitemap_product_count"] == TOTAL
    row2 = df.fetch_store(fetcher(Net(capped_site())), REC, row1["meta"], 15, tmp_path)  # 1 + 2 + 12
    assert row2["mode"] == "delta" and row2["items"] == 12 and row2["remaining"] == 6
    assert row2["meta"]["crawl"] == "sitemap"  # not authoritative yet: the builder must not drop rows
    assert row2["baseline"] == 0 and row2["changed"] == 0  # the lastmod baseline is already recorded

    row3 = df.fetch_store(fetcher(Net(capped_site())), REC, row2["meta"], 15, tmp_path)
    assert row3["status"] == rf.OK and row3["items"] == 6 and row3["meta"]["crawl"] == "complete"
    assert len(row3["meta"]["handles"]) == TOTAL
    files = sorted(p.name for p in tmp_path.glob(f"{REC.slug}__p*.json.gz"))
    assert files == [f"{REC.slug}__p000{i}.json.gz" for i in (1, 2, 3)]  # numbered, never overwritten


def test_a_cap_error_below_the_cap_is_a_plain_http_error_not_a_fallback() -> None:
    inner = capped_site()

    def handler(url: str) -> rf.HttpResponse:
        if "/products.json" not in url:
            return inner(url)
        page = int(url.rsplit("page=", 1)[1])
        if page > 3:
            return rf.HttpResponse(400, {}, "boom")
        return rf.HttpResponse(200, {}, json.dumps({"products": [product(page * 100 + i) for i in range(PAGE)]}))

    row = df.fetch_store(fetcher(Net(handler)), REC, None, 60, None)
    assert row["status"] == rf.HTTP_ERROR and row["mode"] == "sitemap+crawl" and row["meta"] is None
    assert "HTTP 400 on page 4: boom" in row["detail"]


def test_the_cap_with_an_unusable_sitemap_keeps_the_pages_and_reads_nothing_twice() -> None:
    inner = capped_site()

    def handler(url: str) -> rf.HttpResponse:
        return rf.HttpResponse(404, {}, "none") if url.endswith("/sitemap.xml") else inner(url)

    net = Net(handler)
    row = df.fetch_store(fetcher(net), REC, None, 60, None)
    assert row["status"] == df.PARTIAL and row["items"] == CAP and "sitemap.xml" in row["detail"]
    assert row["meta"]["crawl"] == "sitemap" and net.count("/sitemap.xml") == 1
    assert row["meta"]["handles"] == {}  # the builder adds none of them: still new next time


def test_error_detail_reaches_the_markdown_table() -> None:
    summary = {"stores": [{"slug": "libas", "status": "http_error", "mode": "crawl", "pages": 40,
                           "requests": 42, "items": 0, "http_429": 0, "seconds": 1.0,
                           "detail": "HTTP 422 on page 101: a | b"}]}
    table = df.to_markdown(summary)
    assert "HTTP 422 on page 101: a / b" in table  # pipes would break the table


def test_main_writes_fetch_state_before_any_build_and_keeps_untouched_stores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = {"crawl": "complete", "next_page": 1, "handles": {"x": ["9", "t"]}}
    st.write_fetch_state({"snitch": other}, tmp_path / "prev.json.gz")
    fresh = {"crawl": "partial", "next_page": 61, "handles": {"h1": ["1", "t"]}}
    summary = {"stores": [
        {"slug": "libas", "status": "partial", "meta": fresh, "mode": "crawl", "pages": 60, "requests": 61,
         "items": 1, "http_429": 0, "seconds": 1},
        {"slug": "voylla", "status": "rate_limited", "meta": None, "mode": "crawl", "pages": 0,
         "requests": 2, "items": 0, "http_429": 1, "seconds": 1},
    ]}
    monkeypatch.setattr(df, "run", lambda *a, **k: summary)
    rc = df.main(["--out", str(tmp_path / "fetch.json"), "--only", "libas,voylla",
                  "--state-in", str(tmp_path / "prev.json.gz")])
    assert rc == 0
    saved = st.read_fetch_state(tmp_path / "fetch-state.json.gz")
    assert saved == {"snitch": other, "libas": fresh}  # voylla had no progress: nothing written


def test_fetch_state_roundtrip_and_corruption_fails_closed(tmp_path: Path) -> None:
    st.write_fetch_state({"a": {"crawl": "partial"}}, tmp_path / "f.json.gz")
    assert st.read_any_store_meta(tmp_path / "f.json.gz") == {"a": {"crawl": "partial"}}
    (tmp_path / "bad.json.gz").write_bytes(b"not gzip")
    with pytest.raises(st.StateError):
        st.read_fetch_state(tmp_path / "bad.json.gz")


def test_load_pages_latest_lets_the_newest_file_win(tmp_path: Path) -> None:
    def write(n: int, title: str) -> None:
        (tmp_path / f"libas__p{n:04d}.json.gz").write_bytes(
            gzip.compress(json.dumps({"products": [{"id": 1, "title": title}, {"id": n + 10}]}).encode())
        )

    write(1, "old")
    write(2, "new")
    got = {p["id"]: p for p in load_pages_latest(tmp_path, "libas")}
    assert got[1]["title"] == "new" and set(got) == {1, 11, 12}


def test_state_v3_roundtrips_unicode_rows_and_v2_files_stay_readable(tmp_path: Path) -> None:
    row = st.StateRow("libas", "1", "h", {"prod_name": "Kurta नमस्ते ❤"},
                      np.ones(st.TEXT_DIM, np.float32), np.ones(st.CLIP_DIM, np.float32))
    state = st.IndexState([row], {"libas": "ok"}, "t")
    st.write_state(state, tmp_path / "v3.npz")
    back = st.read_state(tmp_path / "v3.npz")
    assert back.rows[0].row == row.row and st.SCHEMA_VERSION == 3

    # a v2 file as the previous schema wrote it (fixed-width unicode row_json column)
    arrays = {
        "store": np.array(["libas"]), "article_id": np.array(["1"]), "content_hash": np.array(["h"]),
        "row_json": np.array([json.dumps(row.row, sort_keys=True, ensure_ascii=False)]),
        "text_vec": np.ones((1, st.TEXT_DIM), np.float32), "clip_vec": np.ones((1, st.CLIP_DIM), np.float32),
    }
    header = {"schema_version": 2, "built_at": "t", "rows": 1, "dims": {"text": st.TEXT_DIM, "clip": st.CLIP_DIM},
              "store_status": {"libas": "ok"}, "checksum": st._checksum(arrays)}  # noqa: SLF001
    np.savez_compressed(tmp_path / "v2.npz", header=np.array(json.dumps(header)), **arrays)
    old = st.read_state(tmp_path / "v2.npz")
    assert old.rows[0].row == row.row and old.store_meta == {}


def test_slug_fixture_is_the_libas_store() -> None:
    assert STORE_REGISTRY["libas"].domain == DOM


def test_held_products_are_refreshed_before_new_ones_at_a_page_capped_store() -> None:
    """Each costs one request there, and the budget rarely reaches all of them."""
    old, same = "2026-10-01T00:00:00+00:00", "2026-11-01T00:00:00+00:00"
    handles = {f"h{n}": [str(n), old, old if n <= 3 else same] for n in range(1, CAP + 1)}
    meta = {"crawl": "sitemap", "next_page": 1, "handles": handles}
    net = Net(capped_site())
    df.fetch_store(fetcher(net), REC, meta, 12, None)
    asked = [u.rsplit("/products/", 1)[1] for u in net.urls if "/products/h" in u]
    assert asked[:3] == ["h1.js", "h2.js", "h3.js"] and len(asked) > 3
