"""delta_fetch: collection-based crawl when /products.json is page-capped and the sitemap is empty,
and the sitemap diagnostics. Scaled down like tests/test_delta_fetch_cap.py (page size 10, cap 100
items). Hermetic: fake HTTP, no network."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
sys.path.insert(0, str(Path(__file__).parent))
import delta_fetch as df  # noqa: E402
import refresh_feed as rf  # noqa: E402
from test_delta_fetch import (  # noqa: E402
    COMPLETE,
    DOM,
    REC,
    ROBOTS,
    Net,
    fetcher,
    product,
    sitemap_index,
)

from src.refresh import delta  # noqa: E402

PAGE = 10
CAP_BODY = '{"errors":"Page * Limit exceeds the 25000 limit."}'
# three collections of 40 products with overlaps: a = 1..40 (all already served by the page
# crawl), b = 101..140, c = 121..160 (121..140 overlap b)
COLLECTIONS = {"a": range(1, 41), "b": range(101, 141), "c": range(121, 161)}


@pytest.fixture(autouse=True)
def small_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rf, "FEED_PAGE_SIZE", PAGE)
    monkeypatch.setattr(df, "PAGE_CAP_ITEMS", 100)


def site(sitemap_body: str | None = None, updated: dict[int, str] | None = None):  # noqa: ANN201
    updated = updated or {}

    def prod(n: int) -> dict:
        return product(n, updated.get(n, "2026-11-01T00:00:00+00:00"))

    def handler(url: str) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return ROBOTS
        if url.endswith("/sitemap.xml"):
            return rf.HttpResponse(200, {"content-type": "application/xml"}, sitemap_body or sitemap_index())
        if "/collections.json" in url:
            cols = [{"handle": h, "products_count": len(r)} for h, r in COLLECTIONS.items()]
            cols += [{"handle": "all", "products_count": 999}, {"handle": "empty", "products_count": 0}]
            return rf.HttpResponse(200, {}, json.dumps({"collections": cols}))
        if "/collections/" in url:
            handle = url.split("/collections/")[1].split("/")[0]
            page = int(url.rsplit("page=", 1)[1])
            ids = list(COLLECTIONS[handle])[(page - 1) * PAGE : page * PAGE]
            return rf.HttpResponse(200, {}, json.dumps({"products": [prod(n) for n in ids]}))
        page = int(url.rsplit("page=", 1)[1])
        if page > 10:
            return rf.HttpResponse(400, {}, CAP_BODY)
        return rf.HttpResponse(200, {}, json.dumps({"products": [prod((page - 1) * PAGE + i + 1) for i in range(PAGE)]}))

    return handler


def test_page_cap_with_an_empty_sitemap_falls_back_to_collections_and_resumes() -> None:
    net = Net(site())
    row1 = df.fetch_store(fetcher(net), REC, None, requests=16, raw_dir=None)
    assert row1["mode"] == "crawl+collections" and row1["status"] == df.PARTIAL
    assert "400" in row1["detail"] and "collection crawl" in row1["detail"]
    assert row1["items"] == 100  # the 10 capped pages; collections ran with the 2 pages left
    assert net.count("page=11") == 1
    assert row1["meta"]["crawl"] == "collections" and row1["meta"]["coll"]["names"] == ["a", "b", "c"]
    assert "all" not in row1["meta"]["coll"]["names"] and "empty" not in row1["meta"]["coll"]["names"]

    meta, emitted, runs = row1["meta"], [], 0
    while meta["crawl"] != "complete":
        row = df.fetch_store(fetcher(Net(site())), REC, meta, requests=12, raw_dir=None)
        # the sitemap is tried first every run (run D: libas never re-read it); empty -> collections
        assert row["mode"] == "delta+collections" and row["pages"] <= 12
        meta, runs = row["meta"], runs + 1
        emitted.append(row["items"])
        assert runs < 6
    assert sum(emitted) == 60  # ids 101..160 once each: overlaps and the already known 1..40 deduped
    assert len(meta["handles"]) == 160 and meta["via"] == "collections"


def test_every_collection_request_stays_polite_and_429_stops_with_the_cursor_kept() -> None:
    inner = site()

    def handler(url: str) -> rf.HttpResponse:
        if "/collections/b/" in url:
            return rf.HttpResponse(429, {}, "")
        return inner(url)

    row = df.fetch_store(fetcher(Net(handler)), REC, None, requests=60, raw_dir=None)
    assert row["status"] == df.PARTIAL and "429" in row["detail"]
    assert row["meta"]["coll"]["idx"] == 1 and row["meta"]["coll"]["page"] == 1  # stopped AT b
    assert row["meta"]["crawl"] == "collections"


def test_a_finished_collection_pass_restarts_next_run_and_emits_only_changed_products() -> None:
    meta = {"crawl": "complete", "via": "collections", "next_page": 1,
            "handles": {f"h{n}": [str(n), "2026-11-01T00:00:00+00:00"] for n in range(1, 161)}}
    changed = {105: "2026-12-01T00:00:00+00:00"}
    row = df.fetch_store(fetcher(Net(site(updated=changed))), REC, meta, requests=60, raw_dir=None)
    assert row["mode"] == "delta+collections" and row["items"] == 1  # only h105 is newer than stored
    assert row["meta"]["crawl"] == "complete" and row["meta"]["handles"]["h105"][1] == changed[105]


def test_delta_mode_on_a_sitemap_fallback_store_switches_to_collections() -> None:
    prev = {"crawl": "sitemap", "next_page": 1,
            "handles": {f"h{n}": [str(n), "2026-11-01T00:00:00+00:00"] for n in range(1, 101)}}
    row = df.fetch_store(fetcher(Net(site())), REC, prev, requests=60, raw_dir=None)
    assert row["mode"] == "delta+collections" and row["items"] == 60
    assert row["meta"]["crawl"] == "complete"
    assert row["sitemap_diag"]["index"]["status"] == 200  # why the sitemap was abandoned stays visible


def test_empty_sitemap_diagnostics_name_status_counts_child_verdicts_and_robots() -> None:
    index = (
        f"<sitemapindex><sitemap><loc>https://{DOM}/sitemap_products_1.xml</loc></sitemap>"
        f"<sitemap><loc>https://other.example/sitemap_products_2.xml</loc></sitemap>"
        f"<sitemap><loc>https://{DOM}/sitemap_pages_1.xml</loc></sitemap>"
        f"<sitemap><loc>http://{DOM}/sitemap_products_3.xml</loc></sitemap></sitemapindex>"
    )
    child = "<urlset><url><loc>https://x/collections/a</loc></url></urlset>"  # urls, none a product

    def handler(url: str) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            # disallows a child the fetch never follows (not a product sitemap), so the store still
            # reaches the empty-sitemap diagnostics and they report the rule
            return rf.HttpResponse(200, {}, "User-agent: *\nDisallow: /sitemap_pages_1.xml\n")
        if url.endswith("/sitemap.xml"):
            return rf.HttpResponse(200, {"content-type": "text/xml"}, index)
        if "sitemap_products_1.xml" in url:
            return rf.HttpResponse(200, {"content-type": "text/xml"}, child)
        raise AssertionError(url)

    row = df.fetch_store(fetcher(Net(handler)), REC, COMPLETE, 60, None)
    assert row["status"] == df.SITEMAP_EMPTY and row["meta"] is None
    diag = row["sitemap_diag"]
    assert diag["index"]["status"] == 200 and diag["index"]["sitemap"] == 4 and diag["index"]["url"] == 0
    verdicts = {c["path"]: c["verdict"] for c in diag["children"]}
    assert verdicts == {"/sitemap_products_1.xml": "ok", "/sitemap_products_2.xml": "foreign_host",
                        "/sitemap_pages_1.xml": "not_product", "/sitemap_products_3.xml": "not_https"}
    followed = next(c for c in diag["children"] if c["verdict"] == "ok")
    assert followed["status"] == 200 and followed["url"] == 1 and followed["product_url"] == 0
    assert diag["robots"]["disallowed"] == ["/sitemap_pages_1.xml"]
    assert "robots disallows ['/sitemap_pages_1.xml']" in row["detail"]


def test_a_sitemap_child_disallowed_by_robots_is_never_requested() -> None:
    # final review of #172: robots.txt used to gate only /products.json; the delta fetch then read
    # a disallowed child sitemap anyway (this test's earlier version asserted exactly that)
    index = f"<sitemapindex><sitemap><loc>https://{DOM}/sitemap_products_1.xml</loc></sitemap></sitemapindex>"
    requested: list[str] = []

    def handler(url: str) -> rf.HttpResponse:
        requested.append(url)
        if url.endswith("/robots.txt"):
            return rf.HttpResponse(200, {}, "User-agent: *\nDisallow: /sitemap_products_1.xml\n")
        if url.endswith("/sitemap.xml"):
            return rf.HttpResponse(200, {"content-type": "text/xml"}, index)
        raise AssertionError(f"requested a robots-disallowed URL: {url}")

    row = df.fetch_store(fetcher(Net(handler)), REC, COMPLETE, 60, None)
    assert row["status"] == rf.ROBOTS_DISALLOWED
    assert "robots.txt disallows /sitemap_products_1.xml" in row["detail"]
    assert [u.rsplit("/", 1)[1] for u in requested] == ["robots.txt", "sitemap.xml"]


def test_fetcher_refuses_a_domain_whose_robots_was_never_read() -> None:
    fx = fetcher(Net(lambda url: rf.HttpResponse(200, {}, "{}")))
    res = rf.FetchResult(slug="x", status=rf.OK, fetched_at="t")
    assert fx._page(f"https://{DOM}/sitemap.xml", res) is None  # noqa: SLF001
    assert res.status == rf.ROBOTS_DISALLOWED and "was not read" in res.detail
    assert res.requests == 0


def test_index_children_and_count_entries_helpers() -> None:
    text = f"<sitemapindex><sitemap><loc>https://{DOM}/sitemap_products_1.xml</loc></sitemap></sitemapindex>"
    assert delta.index_children(text, DOM) == [(f"https://{DOM}/sitemap_products_1.xml", "ok")]
    urls = f"<urlset><url><loc>https://{DOM}/products/a</loc></url><url><loc>https://{DOM}/pages/b</loc></url></urlset>"
    assert delta.count_entries(urls) == {"sitemap": 0, "url": 2, "product_url": 1}
