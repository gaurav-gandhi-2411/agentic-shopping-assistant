"""Page mode: a store whose sitemap lastmod is unusable (most handles "moved") is refreshed from the
bulk ``/products.json`` pages instead of one request per handle. Hermetic: fake HTTP, tmp_path."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
sys.path.insert(0, str(Path(__file__).parent))
import delta_fetch as df  # noqa: E402
import incremental_build as ib  # noqa: E402
import refresh_feed as rf  # noqa: E402
from test_delta_fetch import (  # noqa: E402
    REC,
    ROBOTS,
    Net,
    fetcher,
    js_product,
    product_sitemap,
    sitemap_index,
)
from test_incremental_build import FakeEmbedder  # noqa: E402

from src.refresh import incremental as inc  # noqa: E402
from src.refresh import state as st  # noqa: E402

PAGE = 10
OLD, NEW = "2026-11-01T00:00:00+00:00", "2026-12-14T00:00:00+00:00"


@pytest.fixture(autouse=True)
def small_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rf, "FEED_PAGE_SIZE", PAGE)


def feed_product(n: int) -> dict:
    """A ``/products.json`` item: variant-level ``available``, decimal price, ``updated_at``."""
    return {
        "id": n, "handle": f"h{n}", "title": f"P{n}", "vendor": "V", "product_type": "Kurta",
        "body_html": "d", "tags": [], "updated_at": NEW,
        "variants": [{"id": n, "price": "999.00", "available": True}],
        "images": [{"src": f"https://cdn.example/{n}.jpg"}],
    }


def site(total: int, lastmod: str = NEW, pages_error_from: int | None = None):
    """Sitemap of ``total`` handles at ``lastmod``; feed pages of PAGE products; ``.js`` per handle."""

    def handler(url: str) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return ROBOTS
        if url.endswith("/sitemap.xml"):
            return rf.HttpResponse(200, {}, sitemap_index("sitemap_products_1.xml"))
        if "sitemap_products_1.xml" in url:
            return rf.HttpResponse(
                200, {}, product_sitemap({f"h{i}": lastmod for i in range(1, total + 1)})
            )
        if "/products.json" in url:
            page = int(url.rsplit("page=", 1)[1])
            if pages_error_from is not None and page >= pages_error_from:
                return rf.HttpResponse(400, {}, '{"errors":"Page * Limit exceeds the 25000 limit."}')
            ids = range((page - 1) * PAGE + 1, min(page * PAGE, total) + 1)
            return rf.HttpResponse(200, {}, json.dumps({"products": [feed_product(n) for n in ids]}))
        handle = url.rsplit("/products/", 1)[1][: -len(".js")]
        return rf.HttpResponse(200, {}, json.dumps(js_product(int(handle[1:]))))

    return handler


def meta_for(total: int, lastmod: str = OLD, **extra) -> dict:
    return {
        "crawl": "complete", "next_page": 1,
        "handles": {f"h{i}": [str(i), OLD, lastmod] for i in range(1, total + 1)}, **extra,
    }


def test_store_with_unusable_lastmod_is_refreshed_in_pages_and_completes(tmp_path: Path) -> None:
    net = Net(site(60))  # every one of 60 handles moved: 100% > 50%
    row = df.fetch_store(fetcher(net), REC, meta_for(60), 80, tmp_path)
    assert row["lastmod_unusable"] is True and row["lastmod_moved_ratio"] == 1.0
    assert net.count("/products/") == 0 and net.count("/products.json") == 7  # 6 full pages + the empty one that ends the feed
    assert (row["status"], row["items"], row["pages"], row["page_mode"]) == (rf.OK, 60, 7, "complete")
    assert row["requests"] == 1 + 2 + 7  # robots + sitemaps + pages
    assert row["meta"]["crawl"] == "complete" and "page_mode" not in row["meta"]
    assert all(v[2] == NEW for v in row["meta"]["handles"].values())  # new lastmod baseline
    assert row["sitemap_complete"] is True  # the sitemap-drop rule still gets its handle set


def test_store_with_usable_lastmod_stays_per_handle() -> None:
    sm = {f"h{i}": OLD for i in range(1, 61)}
    sm["h3"] = NEW  # 1 of 60 moved
    handler = site(60, OLD)

    def h(url: str) -> rf.HttpResponse:
        if "sitemap_products_1.xml" in url:
            return rf.HttpResponse(200, {}, product_sitemap(sm))
        return handler(url)

    net = Net(h)
    row = df.fetch_store(fetcher(net), REC, meta_for(60), 80, None)
    assert "lastmod_unusable" not in row and net.count("/products.json") == 0
    assert net.count("/products/") == 1 and row["changed"] == 1


def test_small_store_without_enough_baseline_gets_no_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rf, "FEED_PAGE_SIZE", 1)  # backlog 10 == 10 pages: the backlog rule is off
    net = Net(site(10))  # 10 < LASTMOD_MIN_KNOWN handles with a stored lastmod
    row = df.fetch_store(fetcher(net), REC, meta_for(10), 80, None)
    assert "lastmod_unusable" not in row and net.count("/products.json") == 0


def test_ratio_is_configurable() -> None:
    sm = {f"h{i}": (NEW if i <= 30 else OLD) for i in range(1, 61)}  # 50% moved

    def h(url: str) -> rf.HttpResponse:
        if "sitemap_products_1.xml" in url:
            return rf.HttpResponse(200, {}, product_sitemap(sm))
        return site(60)(url)

    at_default = df.fetch_store(fetcher(Net(h)), REC, meta_for(60), 80, None)
    assert "lastmod_unusable" not in at_default  # 0.5 is not above 0.5
    low = df.fetch_store(fetcher(Net(h)), REC, meta_for(60), 80, None, lastmod_ratio=0.4)
    assert low["lastmod_unusable"] is True


def test_budget_shortfall_keeps_progress_then_resumes_at_the_cursor(tmp_path: Path) -> None:
    net1 = Net(site(60))
    r1 = df.fetch_store(fetcher(net1), REC, meta_for(60), 7, tmp_path)  # robots + 2 sitemap + 4 pages
    assert (r1["status"], r1["pages"], r1["items"], r1["page_mode"]) == (df.PARTIAL, 4, 40, "partial")
    assert r1["meta"]["page_mode"] is True and r1["meta"]["page_next"] == 5
    assert net1.count("/products/") == 0

    net2 = Net(site(60))
    r2 = df.fetch_store(fetcher(net2), REC, r1["meta"], 80, tmp_path)
    pages = [u.rsplit("page=", 1)[1] for u in net2.urls if "/products.json" in u]
    assert pages == ["5", "6", "7"]  # resumed, not restarted, and no per-handle fallback
    assert (r2["status"], r2["items"], r2["page_mode"]) == (rf.OK, 20, "complete")
    assert "page_mode" not in r2["meta"] and "page_next" not in r2["meta"]


def test_http_400_past_the_page_cap_ends_the_pass_and_is_never_retried() -> None:
    net = Net(site(60, pages_error_from=4))
    row = df.fetch_store(fetcher(net), REC, meta_for(60), 80, None)
    assert net.count("page=4") == 1 and net.count("page=5") == 0  # one try, no retry
    assert row["status"] == rf.OK and row["pages"] == 3 and "HTTP 400" in row["page_cap"]


@pytest.mark.parametrize(
    "body", ['{"errors":"Bad Request"}', "<html><body>Request blocked by WAF</body></html>"]
)
def test_a_400_without_the_cap_body_is_an_error_not_the_end_of_pages(body: str) -> None:
    base = site(60)

    def h(url: str) -> rf.HttpResponse:
        if "page=3" in url:
            return rf.HttpResponse(400, {}, body)
        return base(url)

    meta = meta_for(60)
    row = df.fetch_store(fetcher(Net(h)), REC, meta, 80, None)
    assert row["status"] == rf.HTTP_ERROR and "HTTP 400" in row["detail"]
    assert row["page_mode"] == "partial" and "page_cap" not in row
    assert row["meta"] is None  # a stopped store keeps its previous meta: ids are not erased
    assert all(v[0] for v in meta["handles"].values())


def test_store_above_the_page_cap_is_not_page_refreshed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(df, "PAGE_CAP_ITEMS", 50)  # sitemap of 60 > 50 (libas: 26,134 > 25,000)
    net = Net(site(60))
    row = df.fetch_store(fetcher(net), REC, meta_for(60), 80, None)
    assert "lastmod_unusable" not in row and net.count("/products.json") == 0


def test_a_429_mid_pass_keeps_pages_so_far_and_the_cursor() -> None:
    base = site(60)

    def h(url: str) -> rf.HttpResponse:
        if "page=3" in url:
            return rf.HttpResponse(429, {}, "")
        return base(url)

    row = df.fetch_store(fetcher(Net(h)), REC, meta_for(60), 80, None)
    assert row["status"] == df.PARTIAL and row["pages"] == 2 and row["items"] == 20
    assert row["meta"]["page_mode"] is True and row["meta"]["page_next"] == 3


def _item(n: int) -> dict:
    p = feed_product(n)
    return p


def test_full_page_refresh_through_the_builder_keeps_unchanged_rows_and_their_vectors(
    tmp_path: Path,
) -> None:
    """Content hash is the change signal: 60 products fetched, 58 unchanged (vectors reused, nothing
    embedded), 1 changed price re-embedded only if its text changed, 1 new."""
    prev_rows = []
    for n in range(1, 61):
        it = inc.item_view(_item(n))
        prev_rows.append(
            st.StateRow(
                REC.slug, str(n), inc.content_hash(it),
                {"article_id": str(n), "prod_name": f"P{n}", "search_text": f"P{n}", "pdp_handle": f"h{n}"},
                np.full(st.TEXT_DIM, n, np.float32), np.full(st.CLIP_DIM, n, np.float32),
            )
        )
    prev = st.IndexState(prev_rows, {REC.slug: "ok"}, "t", {})

    base = site(61)  # h61 is new

    def h(url: str) -> rf.HttpResponse:
        if "/products.json" in url and url.endswith("page=1"):
            items = [feed_product(n) for n in range(1, 11)]
            items[0]["variants"][0]["price"] = "1099.00"  # h1: price changed
            return rf.HttpResponse(200, {}, json.dumps({"products": items}))
        return base(url)

    row = df.fetch_store(fetcher(Net(h)), REC, meta_for(60), 80, tmp_path)
    assert row["status"] == rf.OK and row["items"] == 61
    feeds = ib.load_feeds({"stores": [row]}, tmp_path)

    def prepare(slug: str, products: list[dict]) -> list[dict]:
        return [
            {"article_id": str(p["id"]), "prod_name": p["title"], "gender": "women",
             "search_text": p["title"], "pdp_handle": p["handle"], "store": slug}
            for p in products
        ]

    emb = FakeEmbedder()
    res = inc.build_incremental(feeds, prev, prepare, emb)
    rep = next(s for s in res.report["stores"] if s["slug"] == REC.slug)
    assert (rep["fetched"], rep["unchanged"], rep["changed"], rep["new"], rep["kept"]) == (61, 59, 1, 1, 61)
    # h1's search_text is unchanged: its vectors are reused; only the new row is embedded
    assert rep["texts_embedded"] == 1 and rep["vectors_reused"] == 1
    by_id = {r.article_id: r for r in res.state.rows}
    assert float(by_id["5"].text_vec[0]) == 5.0 and float(by_id["1"].text_vec[0]) == 1.0
