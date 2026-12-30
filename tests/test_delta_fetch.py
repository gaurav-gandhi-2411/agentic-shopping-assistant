"""scripts/ops/delta_fetch.py + src/refresh/delta.py: sitemap change detection, resumable crawl,
429 handling, and the builder semantics for incremental feeds. Hermetic: fake HTTP, fake clock."""

from __future__ import annotations

import gzip
import json
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import delta_fetch as df  # noqa: E402
import refresh_feed as rf  # noqa: E402
from incremental_build import load_feeds  # noqa: E402

from src.config.store_registry import STORE_REGISTRY  # noqa: E402
from src.refresh import delta  # noqa: E402
from src.refresh import incremental as inc  # noqa: E402
from src.refresh import state as st  # noqa: E402

NOW = datetime(2026, 12, 7, 2, 0, tzinfo=timezone.utc)
REC = STORE_REGISTRY["libas"]
DOM = REC.domain
ROBOTS = rf.HttpResponse(200, {}, "User-agent: *\nAllow: /\n")
PAGE = rf.FEED_PAGE_SIZE


def product(n: int, updated: str = "2026-11-01T00:00:00+00:00") -> dict:
    return {"id": n, "handle": f"h{n}", "title": f"P{n}", "updated_at": updated}


def js_product(n: int) -> dict:
    """``/products/<handle>.js`` body shape: top-level product, prices in minor units, one
    available variant, image URLs as strings."""
    return {
        "id": n, "handle": f"h{n}", "title": f"P{n}", "vendor": "V", "type": "Kurta",
        "description": "<p>d</p>", "tags": ["t"], "price": 99900,
        "variants": [{"id": n, "price": 99900, "available": True}],
        "images": [f"//cdn.example/{n}.jpg"],
    }


def feed_page(start: int, count: int) -> rf.HttpResponse:
    return rf.HttpResponse(200, {}, json.dumps({"products": [product(start + i) for i in range(count)]}))


def sitemap_index(*files: str) -> str:
    body = "".join(f"<sitemap><loc>https://{DOM}/{f}</loc></sitemap>" for f in files)
    return f'<?xml version="1.0"?><sitemapindex xmlns="x">{body}</sitemapindex>'


def product_sitemap(items: dict[str, str]) -> str:
    body = "".join(
        f"<url><loc>https://{DOM}/products/{h}</loc><lastmod>{lm}</lastmod></url>"
        for h, lm in items.items()
    )
    return f'<?xml version="1.0"?><urlset xmlns="x">{body}</urlset>'


class Net:
    """Routes by a handler ``url -> HttpResponse``; records every URL."""

    def __init__(self, handler: Callable[[str], rf.HttpResponse]) -> None:
        self.handler = handler
        self.urls: list[str] = []

    def __call__(self, url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        self.urls.append(url)
        return self.handler(url)

    def count(self, part: str) -> int:
        return sum(part in u for u in self.urls)


def fetcher(net: Net, sleeps: list[float] | None = None) -> rf.StoreFetcher:
    clock = [0.0]
    log = sleeps if sleeps is not None else []

    def sleep(s: float) -> None:
        log.append(s)
        clock[0] += s

    th = rf.DomainThrottle(clock=lambda: clock[0], sleep=sleep)
    return rf.StoreFetcher(net, throttle=th, sleep=sleep, now=lambda: NOW)


def paged_handler(total: int, fail_from_page: int | None = None, fail: rf.HttpResponse | None = None):
    """Feed with ``total`` products, all of them listed; robots OK; optional failure from a page on."""

    def handler(url: str) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return ROBOTS
        if url.endswith("/sitemap.xml"):
            return rf.HttpResponse(200, {}, sitemap_index("sitemap_products_1.xml"))
        if "sitemap_products_1.xml" in url:
            lm = "2026-11-01T00:00:00+00:00"
            return rf.HttpResponse(200, {}, product_sitemap({f"h{n}": lm for n in range(total)}))
        page = int(url.rsplit("page=", 1)[1])
        if fail_from_page is not None and page >= fail_from_page:
            assert fail is not None
            return fail
        start = (page - 1) * PAGE
        return feed_page(start, max(0, min(PAGE, total - start)))

    return handler


# --- pure sitemap logic -------------------------------------------------------------------------


def test_sitemap_index_keeps_only_same_host_https_product_sitemaps() -> None:
    text = (
        f"<sitemapindex><sitemap><loc>https://{DOM}/sitemap_products_1.xml?from=1&amp;to=2</loc></sitemap>"
        f"<sitemap><loc>https://{DOM}/sitemap_pages_1.xml</loc></sitemap>"
        "<sitemap><loc>https://evil.example/sitemap_products_1.xml</loc></sitemap>"
        f"<sitemap><loc>http://{DOM}/sitemap_products_2.xml</loc></sitemap></sitemapindex>"
    )
    assert delta.parse_sitemap_index(text, DOM) == [f"https://{DOM}/sitemap_products_1.xml?from=1&to=2"]


def test_product_sitemap_extracts_handles_and_lastmod_and_skips_unsafe_handles() -> None:
    text = product_sitemap({"a-1": "2026-11-02T10:00:00Z", "b%20c": ""})
    text += f"<url><loc>https://{DOM}/products/a b$</loc></url><url><loc>https://{DOM}/pages/x</loc></url>"
    assert delta.parse_product_sitemap(text) == {"a-1": "2026-11-02T10:00:00Z", "b%20c": ""}


def test_sitemap_with_entity_declaration_is_rejected() -> None:
    bomb = '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><urlset>&a;</urlset>'
    with pytest.raises(delta.SitemapError):
        delta.parse_product_sitemap(bomb)
    with pytest.raises(delta.SitemapError):
        delta.parse_sitemap_index(bomb, DOM)


def test_is_newer_compares_instants_across_offsets_and_treats_garbage_as_changed() -> None:
    assert not delta.is_newer("2026-11-01T05:30:00+05:30", "2026-11-01T00:00:00Z")  # same instant
    assert delta.is_newer("2026-11-02T00:00:00Z", "2026-11-01T23:00:00Z")
    assert delta.is_newer("garbage", "2026-11-01T00:00:00Z")
    assert not delta.is_newer("", "")


def test_plan_delta_new_changed_gone() -> None:
    lm = "2026-11-01T00:00:00Z"
    # [id, product updated_at, stored sitemap lastmod]; "e" has no baseline yet, "f" has no slot at all
    known = {
        "a": ["1", "2030-01-01T00:00:00Z", lm],
        "b": ["2", "2030-01-01T00:00:00Z", lm],
        "c": ["3", "", lm],
        "e": ["4", "2020-01-01T00:00:00Z", ""],
        "f": ["5", "2020-01-01T00:00:00Z"],
    }
    sm = {"a": lm, "b": "2026-11-05T00:00:00Z", "d": "2026-11-05T00:00:00Z", "e": lm, "f": lm}
    new, changed, gone, baseline = delta.plan_delta(sm, known)
    # product updated_at plays no part: a (updated_at far in the future) is unchanged, e/f only get
    # a baseline recorded instead of being refetched
    assert (new, changed, gone, baseline) == (["d"], ["b"], ["c"], ["e", "f"])


def test_sitemap_hosts_accept_the_www_apex_alias_over_https_and_nothing_else() -> None:
    """Run C: libas.in's sitemap listed 48 children, all on www.libas.in, all rejected."""
    kids = [f"sitemap_products_{i}.xml" for i in range(1, 46)]
    kids += ["sitemap_agentic_discovery.xml", "sitemap_pages_1.xml", "sitemap_collections_1.xml"]
    body = "".join(f"<sitemap><loc>https://www.libas.in/{f}</loc></sitemap>" for f in kids)
    verdicts = dict(delta.index_children(f"<sitemapindex>{body}</sitemapindex>", "libas.in"))
    assert len(verdicts) == 48
    ok = [u for u, v in verdicts.items() if v == "ok"]
    assert len(ok) == 45  # only the sitemap_products_N.xml files are followed
    assert verdicts["https://www.libas.in/sitemap_agentic_discovery.xml"] == "not_product"
    assert verdicts["https://www.libas.in/sitemap_pages_1.xml"] == "not_product"

    def verdict(url: str, domain: str) -> str:
        text = f"<sitemapindex><sitemap><loc>{url}</loc></sitemap></sitemapindex>"
        return delta.index_children(text, domain)[0][1]

    assert verdict("https://libas.in/sitemap_products_1.xml", "libas.in") == "ok"
    assert verdict("https://libas.in/sitemap_products_1.xml", "www.libas.in") == "ok"  # either way round
    assert verdict("http://www.libas.in/sitemap_products_1.xml", "libas.in") == "not_https"
    assert verdict("https://cdn.libas.in/sitemap_products_1.xml", "libas.in") == "foreign_host"
    assert verdict("https://evil-libas.in/sitemap_products_1.xml", "libas.in") == "foreign_host"
    assert verdict("https://libas.in.evil.example/sitemap_products_1.xml", "libas.in") == "foreign_host"


# --- resumable crawl ----------------------------------------------------------------------------


def test_crawl_stops_at_the_page_budget_with_a_cursor_then_resumes_to_complete(tmp_path: Path) -> None:
    net = Net(paged_handler(PAGE * 2 + 10))  # 3 feed pages: 250, 250, 10
    fx = fetcher(net)
    row1 = df.fetch_store(fx, REC, None, requests=1 + 2 + 2, raw_dir=tmp_path)
    assert row1["status"] == df.PARTIAL and row1["mode"] == "sitemap+crawl" and row1["items"] == 2 * PAGE
    assert row1["meta"]["crawl"] == "partial" and row1["meta"]["next_page"] == 3
    assert net.count("page=") == 2

    net2 = Net(paged_handler(PAGE * 2 + 10))
    row2 = df.fetch_store(fetcher(net2), REC, row1["meta"], requests=1 + 2 + 2, raw_dir=tmp_path)
    assert row2["status"] == rf.OK and row2["items"] == 10
    assert net2.count("page=1") == 0 and net2.count("page=3") == 1  # resumed, not restarted
    assert row2["meta"]["crawl"] == "complete" and len(row2["meta"]["handles"]) == 2 * PAGE + 10
    saved = json.loads(gzip.decompress((tmp_path / f"{REC.slug}__p0002.json.gz").read_bytes()))
    assert len(saved["products"]) == 10  # this run's products only


def test_crawl_429_without_retry_after_stops_at_once_keeps_progress_and_cursor() -> None:
    limited = rf.HttpResponse(429, {}, "")
    net = Net(paged_handler(PAGE * 5, fail_from_page=3, fail=limited))
    sleeps: list[float] = []
    row = df.fetch_store(fetcher(net, sleeps), REC, None, requests=60, raw_dir=None)
    assert row["status"] == df.PARTIAL and "429" in row["detail"] and row["items"] == 2 * PAGE
    assert row["meta"]["next_page"] == 3 and row["meta"]["crawl"] == "partial"
    assert net.count("page=3") == 1  # no retry, no hammering
    assert all(s <= 1.0 for s in sleeps)  # only the limiter's 1 s gaps, no backoff wait


def test_a_429_is_never_waited_for_and_nothing_more_is_sent_to_the_site() -> None:
    sleeps: list[float] = []
    net = Net(paged_handler(PAGE * 5, 2, rf.HttpResponse(429, {"retry-after": "5"}, "")))
    row = df.fetch_store(fetcher(net, sleeps), REC, None, requests=60, raw_dir=None)
    assert row["status"] == df.PARTIAL and net.count("page=2") == 1 and 5.0 not in sleeps
    assert "page=2" in net.urls[-1]


def test_a_429_on_the_first_page_keeps_the_listing_and_no_product() -> None:
    net = Net(paged_handler(PAGE * 5, 1, rf.HttpResponse(429, {}, "")))
    row = df.fetch_store(fetcher(net), REC, None, requests=60, raw_dir=None)
    assert row["status"] == df.PARTIAL and row["sitemap_complete"] and row["items"] == 0
    assert row["meta"] == {"crawl": "partial", "next_page": 1, "handles": {}}


def test_empty_feed_never_becomes_a_complete_crawl() -> None:
    row = df.fetch_store(fetcher(Net(paged_handler(0))), REC, None, requests=5, raw_dir=None)
    assert row["status"] == rf.EMPTY and row["meta"] is None


# --- sitemap delta ------------------------------------------------------------------------------

LASTMOD = "2026-11-01T00:00:00+00:00"
# [id, product updated_at, sitemap lastmod baseline]
KNOWN = {f"h{i}": [str(i), "2026-11-01T00:00:00+00:00", LASTMOD] for i in range(1, 31)}
COMPLETE = {"crawl": "complete", "next_page": 1, "handles": KNOWN}


def delta_handler(sitemap: dict[str, str], product_404: set[str] = frozenset(), limit_on: str = ""):  # type: ignore[assignment]
    def handler(url: str) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return ROBOTS
        if url.endswith("/sitemap.xml"):
            return rf.HttpResponse(200, {}, sitemap_index("sitemap_products_1.xml"))
        if "sitemap_products_1.xml" in url:
            return rf.HttpResponse(200, {}, product_sitemap(sitemap))
        handle = url.rsplit("/products/", 1)[1][: -len(".js")]
        if limit_on and handle == limit_on:
            return rf.HttpResponse(429, {}, "")
        if handle in product_404:
            return rf.HttpResponse(404, {}, "{}")
        n = int(handle[1:])
        return rf.HttpResponse(200, {}, json.dumps(js_product(n)))

    return handler


@pytest.mark.usefixtures("per_handle_only")
def test_delta_fetches_only_new_and_changed_products_and_drops_gone_handles() -> None:
    sm = {h: v[2] for h, v in KNOWN.items()}
    sm["h2"] = "2026-12-01T00:00:00+00:00"  # changed
    sm["h99"] = "2026-12-02T00:00:00+00:00"  # new
    del sm["h30"]  # gone (1 of 30: below the shrink guard)
    net = Net(delta_handler(sm))
    row = df.fetch_store(fetcher(net), REC, COMPLETE, requests=60, raw_dir=None)
    fetched = sorted(u.rsplit("/", 1)[1] for u in net.urls if "/products/" in u)
    assert fetched == ["h2.js", "h99.js"]
    assert (row["new"], row["changed"], row["gone"]) == (1, 1, 1)
    assert row["status"] == rf.OK and row["items"] == 2
    assert "h30" not in row["meta"]["handles"] and row["meta"]["handles"]["h99"][0] == "99"
    assert row["meta"]["handles"]["h2"][1:] == ["", "2026-12-01T00:00:00+00:00"]  # .js has no updated_at; lastmod
    assert row["requests"] == 1 + 1 + 1 + 2  # robots, sitemap index, product sitemap, two products
    assert row["sitemap_product_count"] == 30 and row["baseline"] == 0


def test_delta_with_nothing_new_costs_only_the_sitemap_requests() -> None:
    net = Net(delta_handler({h: v[2] for h, v in KNOWN.items()}))
    row = df.fetch_store(fetcher(net), REC, COMPLETE, requests=60, raw_dir=None)
    assert row["status"] == rf.OK and row["items"] == 0 and net.count("/products/") == 0


@pytest.mark.usefixtures("per_handle_only")
def test_delta_budget_leaves_the_rest_for_the_next_run_and_a_404_is_remembered() -> None:
    sm = {h: v[2] for h, v in KNOWN.items()}
    sm.update({"h91": "2026-12-02T00:00:00Z", "h92": "2026-12-02T00:00:00Z", "h93": "2026-12-02T00:00:00Z"})
    net = Net(delta_handler(sm, product_404={"h91"}))
    # ONE shared budget: robots.txt + 2 sitemap requests + 2 product requests = 5
    row = df.fetch_store(fetcher(net), REC, COMPLETE, requests=5, raw_dir=None)
    assert row["status"] == df.PARTIAL and row["remaining"] == 1 and row["items"] == 1
    assert row["meta"]["handles"]["h91"] == ["", "", "2026-12-02T00:00:00Z"]  # not retried next run
    assert "h93" not in row["meta"]["handles"]  # still queued: picked up next run
    assert net.count("/products/") == 2 and row["requests"] == 5  # never past the budget


def test_delta_budget_too_small_for_the_sitemap_changes_nothing() -> None:
    net = Net(delta_handler({h: v[2] for h, v in KNOWN.items()}))
    row = df.fetch_store(fetcher(net), REC, COMPLETE, requests=2, raw_dir=None)  # robots, index
    assert row["status"] == df.PARTIAL and row["meta"] is None and net.count("/products/") == 0
    assert "budget of 2" in row["detail"] and net.count("sitemap_products_1.xml") == 0


@pytest.mark.usefixtures("per_handle_only")
def test_delta_429_mid_run_keeps_what_was_fetched_and_stops() -> None:
    sm = {h: v[2] for h, v in KNOWN.items()}
    sm.update({"h91": "2026-12-02T00:00:00Z", "h92": "2026-12-02T00:00:00Z"})
    net = Net(delta_handler(sm, limit_on="h92"))
    row = df.fetch_store(fetcher(net), REC, COMPLETE, requests=60, raw_dir=None)
    assert row["status"] == df.PARTIAL and row["items"] == 1
    assert "h91" in row["meta"]["handles"] and "h92" not in row["meta"]["handles"]


def test_delta_empty_or_collapsed_sitemap_fails_closed() -> None:
    row = df.fetch_store(fetcher(Net(delta_handler({}))), REC, COMPLETE, 60, None)
    assert row["status"] == df.SITEMAP_EMPTY and row["meta"] is None
    few = {h: v[2] for h, v in list(KNOWN.items())[:5]}  # 25 of 30 known handles "gone"
    row = df.fetch_store(fetcher(Net(delta_handler(few))), REC, COMPLETE, 60, None)
    # a fall this large is the builder's business (drop_rule.triggers): the fetch reports it whole
    assert row["sitemap_complete"] and row["gone"] == 25


def test_429_on_the_sitemap_keeps_the_cursor_and_touches_no_product() -> None:
    def handler(url: str) -> rf.HttpResponse:
        return ROBOTS if url.endswith("/robots.txt") else rf.HttpResponse(429, {}, "")

    net = Net(handler)
    row = df.fetch_store(fetcher(net), REC, COMPLETE, 60, None)
    assert row["status"] == df.PARTIAL and row["meta"] == COMPLETE and row["items"] == 0  # cursor kept
    assert "429" in row["detail"] and net.count("/products/") == 0


# --- run(): rate floor, summary -----------------------------------------------------------------


def test_run_rejects_a_gap_below_the_etiquette_floor_and_honours_a_wider_one() -> None:
    with pytest.raises(ValueError):
        df.run(["libas"], {}, min_gap_s=0.5)
    stamps: list[float] = []

    def get(url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        stamps.append(time.monotonic())
        return ROBOTS if url.endswith("/robots.txt") else rf.HttpResponse(429, {}, "")

    summary = df.run(["libas"], {}, http_get=get, min_gap_s=1.2)
    assert summary["stores"][0]["status"] == rf.RATE_LIMITED and len(stamps) == 2
    assert stamps[1] - stamps[0] >= 1.19  # the wider gap really is enforced (one real ~1.2 s wait)


# --- builder semantics for incremental feeds ----------------------------------------------------


def _prepare(slug: str, products: list[dict]) -> list[dict]:
    return [
        {"article_id": str(p["id"]), "prod_name": p["title"], "gender": "women",
         "search_text": p["title"], "store": slug}
        for p in products
    ]


class _Emb:
    def embed_text(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), st.TEXT_DIM), dtype=np.float32)

    def embed_clip_text(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), st.CLIP_DIM), dtype=np.float32)


def _prod(n: int, avail: bool = True) -> dict:
    return {"id": n, "title": f"P{n}", "product_type": "Kurta", "body_html": "", "tags": [],
            "variants": [{"price": "100", "available": avail}], "images": []}


def _prev(n: int) -> st.IndexState:
    feed = inc.FeedStore("libas", inc.OK, [_prod(i) for i in range(1, n + 1)])
    return inc.build_incremental([feed], st.IndexState(), _prepare, _Emb()).state


def test_incremental_feed_retains_unfetched_rows_and_persists_the_cursor() -> None:
    prev = _prev(30)
    meta = {"crawl": "partial", "next_page": 3, "handles": {}}
    kids = [{"path": "/s1.xml", "verdict": "ok", "status": 200, "parsed": True, "handles": 31}]
    listed = frozenset(f"h{i}" for i in range(1, 32))
    feed = inc.FeedStore("libas", inc.PARTIAL, [{**_prod(31), "handle": "h31"}], incremental=True,
                         meta=meta, sitemap_handles=listed, sitemap_complete=True,
                         sitemap_children=kids)
    res = inc.build_incremental([feed], prev, _prepare, _Emb())
    rep = res.report["stores"][0]
    assert (rep["retained"], rep["new"], rep["dropped"], rep["kept"]) == (30, 1, 0, 31)
    assert res.state.store_meta["libas"] == {**meta, "previous_listed": 31}
    assert res.state.store_status["libas"] == inc.PARTIAL


def test_known_ids_never_drop_but_a_sold_out_fetched_item_is_dropped() -> None:
    prev = _prev(30)
    known = {str(i) for i in range(1, 30)}  # id 30 is not in the handle map: reported, carried
    feed = inc.FeedStore("libas", inc.OK, [_prod(5, avail=False)], incremental=True,
                         known_ids=known, known_authoritative=True,
                         meta={"crawl": "complete", "next_page": 1, "handles": {}})
    rep = inc.build_incremental([feed], prev, _prepare, _Emb()).report["stores"][0]
    # only id 5 (fetched, sold out: observation-based) drops; id 30 is carried
    assert rep["retained"] == 29 and rep["dropped"] == 1 and rep["known_ids_would_drop"] == 1


def test_carried_over_store_does_not_advance_its_meta() -> None:
    prev = _prev(30)
    prev.store_meta["libas"] = {"crawl": "partial", "next_page": 2, "handles": {}}
    sold_out = [_prod(i, avail=False) for i in range(1, 21)]  # fetched and sold out: 20 of 30 gone
    feed = inc.FeedStore("libas", inc.OK, sold_out, incremental=True,
                         meta={"crawl": "complete", "next_page": 1, "handles": {}})
    res = inc.build_incremental([feed], prev, _prepare, _Emb())  # kept 10 < half: shrink guard
    assert res.report["carried_over_stores"] == {"libas": "shrink_guard"}
    assert res.state.store_meta["libas"]["next_page"] == 2


def test_state_header_roundtrips_store_meta_and_old_files_read_as_empty(tmp_path: Path) -> None:
    state = _prev(3)
    state.store_meta = {"libas": {"crawl": "partial", "next_page": 4, "handles": {"h1": ["1", "t"]}}}
    path = tmp_path / "s.npz"
    st.write_state(state, path)
    assert st.read_state(path).store_meta == state.store_meta
    assert st.read_store_meta(path) == state.store_meta
    state.store_meta = {}
    st.write_state(state, path)
    assert st.read_store_meta(path) == {}
    with pytest.raises(st.StateError):
        st.read_store_meta(tmp_path / "missing.npz")


def test_load_feeds_marks_delta_summary_stores_incremental(tmp_path: Path) -> None:
    complete = {"crawl": "complete", "next_page": 1, "handles": {"h1": ["1", "t"], "h2": ["", "t"]}}
    summary = {"stores": [
        {"slug": "libas", "status": "ok", "meta": complete},
        {"slug": "snitch", "status": "rate_limited", "meta": None},
        {"slug": "voylla", "status": "ok"},  # legacy fetch_pass row, no pages saved
    ]}
    feeds = {f.slug: f for f in load_feeds(summary, tmp_path)}
    assert feeds["libas"].incremental and feeds["libas"].known_ids == {"1"} and feeds["libas"].products == []
    assert not feeds["snitch"].incremental and feeds["snitch"].status == "rate_limited"
    assert feeds["voylla"].status == "no_pages"
