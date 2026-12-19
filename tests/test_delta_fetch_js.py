"""Per-product fetch via ``/products/<handle>.js`` (variant-level ``available``) and its fail-closed
fallback. Run F (49211255503) fetched 2,657 products and the build kept none of them: the
single-product ``.json`` body has no ``available``, so every product looked sold out.

Hermetic: fake HTTP, fake embedder, tmp_path. The ``.js`` body shape here is an ASSUMPTION about
Shopify's storefront (integer minor-unit prices, per-variant ``available``, string image URLs); it
has not been checked against a live store.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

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

LASTMOD = "2026-11-20T08:00:00+00:00"
META = {"crawl": "complete", "next_page": 1, "handles": {"h1": ["1", "", LASTMOD]}}


def _js(n: int, variants: list[dict]) -> str:
    return json.dumps({**js_product(n), "variants": variants})


def test_parse_js_product_maps_minor_units_availability_and_images() -> None:
    body = _js(
        7,
        [
            {"id": 1, "price": 129900, "available": False},
            {"id": 2, "price": 129900, "available": True},
            {"id": 3, "price": 129900},  # no availability key: stays without one
        ],
    )
    p = df.parse_js_product(body)
    assert p is not None
    assert [v.get("available") for v in p["variants"]] == [False, True, None]
    assert [v["price"] for v in p["variants"]] == ["1299.00"] * 3
    assert p["images"] == [{"src": "https://cdn.example/7.jpg"}]
    assert (p["product_type"], p["body_html"], p["id"]) == ("Kurta", "<p>d</p>", 7)


def test_parse_js_product_rejects_non_products_and_odd_prices() -> None:
    assert df.parse_js_product("<html>not json</html>") is None
    assert df.parse_js_product("[]") is None
    assert df.parse_js_product('{"id": 1}') is None  # no variants list
    odd = df.parse_js_product(_js(1, [{"id": 1, "price": "12.50", "available": True}]))
    assert odd is not None and odd["variants"][0]["price"] == "12.50"
    bad = df.parse_js_product(_js(1, [{"id": 1, "price": None, "available": True}]))
    assert bad is not None and bad["variants"][0]["price"] is None


def _site(js_body):
    """Sitemap with h1 (known) + new h2..hN; ``js_body(handle, ext)`` -> HttpResponse."""

    def handler(url: str) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return ROBOTS
        if url.endswith("/sitemap.xml"):
            return rf.HttpResponse(200, {}, sitemap_index("sitemap_products_1.xml"))
        if "sitemap_products_1.xml" in url:
            return rf.HttpResponse(200, {}, product_sitemap({f"h{i}": LASTMOD for i in range(1, 9)}))
        tail = url.rsplit("/products/", 1)[1]
        handle, _, ext = tail.rpartition(".")
        return js_body(handle, ext)

    return handler


@pytest.mark.usefixtures("per_handle_only")
def test_js_products_are_fetched_with_availability_and_recorded(tmp_path: Path) -> None:
    def body(handle: str, ext: str) -> rf.HttpResponse:
        assert ext == "js"  # nothing falls back when .js is a product
        n = int(handle[1:])
        sold_out = n == 3
        return rf.HttpResponse(200, {}, _js(n, [{"id": n, "price": 99900, "available": not sold_out}]))

    net = Net(_site(body))
    row = df.fetch_store(fetcher(net), REC, META, 80, tmp_path)
    assert row["status"] == rf.OK and row["items"] == 7 and row["availability_unknown_fetched"] == 0
    assert all(u.endswith(".js") for u in net.urls if "/products/" in u and "sitemap" not in u)
    assert set(row["meta"]["handles"]) == {f"h{i}" for i in range(1, 9)}


@pytest.mark.usefixtures("per_handle_only")
def test_non_json_js_falls_back_to_json_marks_unknown_and_is_not_recorded(tmp_path: Path) -> None:
    def body(handle: str, ext: str) -> rf.HttpResponse:
        if ext == "js":
            return rf.HttpResponse(200, {}, "<html>storefront page</html>")
        n = int(handle[1:])
        return rf.HttpResponse(
            200, {}, json.dumps({"product": {"id": n, "handle": handle, "title": f"P{n}",
                                             "variants": [{"price": "999.00"}]}})
        )

    net = Net(_site(body))
    row = df.fetch_store(fetcher(net), REC, META, 80, tmp_path)
    assert row["availability_unknown_fetched"] == row["items"] == 7
    assert net.count(".json") == 7 and net.count(".js") == 7 + 7  # .json URLs also end in 'js'+'on'
    assert set(row["meta"]["handles"]) == {"h1"}  # not recorded: retried next run, never assumed


@pytest.mark.usefixtures("per_handle_only")
def test_per_handle_cap_is_separate_from_the_shared_budget(tmp_path: Path) -> None:
    def body(handle: str, ext: str) -> rf.HttpResponse:
        n = int(handle[1:])
        return rf.HttpResponse(200, {}, _js(n, [{"id": n, "price": 99900, "available": True}]))

    net = Net(_site(body))
    row = df.fetch_store(fetcher(net), REC, META, 80, tmp_path, product_requests=3)
    assert row["product_requests"] == 3 and row["items"] == 3 and row["remaining"] == 4
    assert row["status"] == df.PARTIAL and row["requests"] == 1 + 2 + 3  # robots + sitemaps + products
    assert df.DEFAULT_PRODUCT_REQUESTS == 40 and df.DEFAULT_MIN_GAP_S == 2.0


def _prepare(slug: str, products: list[dict]) -> list[dict]:
    return [
        {"article_id": str(p["id"]), "prod_name": p["title"], "gender": "women",
         "search_text": p["title"], "pdp_handle": p["handle"], "store": slug}
        for p in products
    ]


@pytest.mark.usefixtures("per_handle_only")
def test_regression_run_f_fetched_products_with_availability_reach_the_index(tmp_path: Path) -> None:
    """Pipeline, not unit: fetch -> raw pages -> load_feeds -> build. Run F had fetched=2657 and
    new=0, changed=0 because availability was missing. Products that are available must be in
    ``kept``; the sold-out one must not; an availability-unknown one is excluded and counted."""

    def body(handle: str, ext: str) -> rf.HttpResponse:
        n = int(handle[1:])
        if n == 4:  # .js is not a product: the .json fallback has no availability
            if ext == "js":
                return rf.HttpResponse(200, {}, "<html></html>")
            return rf.HttpResponse(200, {}, json.dumps({"product": {
                "id": 4, "handle": "h4", "title": "P4", "variants": [{"price": "999.00"}]}}))
        return rf.HttpResponse(
            200, {}, _js(n, [{"id": n, "price": 99900, "available": n != 3}])
        )

    row = df.fetch_store(fetcher(Net(_site(body))), REC, META, 80, tmp_path)
    assert row["items"] == 7
    feeds = ib.load_feeds({"stores": [row]}, tmp_path)
    prev = st.IndexState([], {}, "t", {})
    res = inc.build_incremental(feeds, prev, _prepare, FakeEmbedder())
    rep = next(s for s in res.report["stores"] if s["slug"] == REC.slug)
    kept = {r.article_id for r in res.state.rows}
    assert rep["fetched"] == 7 and rep["new"] > 0, "run F symptom: fetched>0 but new=0"
    assert kept == {"2", "5", "6", "7", "8"}  # 3 sold out, 4 availability unknown
    assert rep["availability_unknown"] == 1
