"""Dry run #3 (run 50412591987): 9 stores whose registry domain is the bare host but whose sitemap
index lists children on ``www.`` ended ``robots_disallowed`` ("robots.txt was not read for www...").
The fetcher now reads the same-site alias's robots.txt on first use. Hermetic: fake HTTP and clock."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
sys.path.insert(0, str(Path(__file__).parent))
import delta_fetch as df  # noqa: E402
import refresh_feed as rf  # noqa: E402
from test_delta_fetch import (  # noqa: E402
    DOM,
    NOW,
    REC,
    ROBOTS,
    Net,
    fetcher,
    js_product,
    product_sitemap,
)

from src.config.store_registry import STORE_REGISTRY  # noqa: E402

WWW = f"www.{DOM}"
LASTMOD = "2026-11-20T08:00:00+00:00"
META = {
    "crawl": "complete",
    "next_page": 1,
    "handles": {"h1": ["1", "2026-10-01T00:00:00+00:00", LASTMOD]},
}


def www_index(child_host: str = WWW) -> str:
    loc = f"https://{child_host}/sitemap_products_1.xml"
    return f'<?xml version="1.0"?><sitemapindex xmlns="x"><sitemap><loc>{loc}</loc></sitemap></sitemapindex>'


def handler_for(www_robots: rf.HttpResponse, child_host: str = WWW):
    """Bare host serves the index and products; the children live on ``child_host``."""

    def handler(url: str) -> rf.HttpResponse:
        if url == f"https://{DOM}/robots.txt":
            return ROBOTS
        if url.endswith("/robots.txt"):
            return www_robots
        if url.endswith("/sitemap.xml"):
            return rf.HttpResponse(200, {}, www_index(child_host))
        if "sitemap_products_1.xml" in url:
            return rf.HttpResponse(200, {}, product_sitemap({"h1": LASTMOD, "h2": LASTMOD}))
        n = int(url.rsplit("/products/h", 1)[1][: -len(".js")])
        return rf.HttpResponse(200, {}, json.dumps(js_product(n)))

    return handler


def test_www_children_are_fetched_after_reading_www_robots_once() -> None:
    net = Net(handler_for(ROBOTS))
    row = df.fetch_store(fetcher(net), REC, META, requests=80, raw_dir=None)
    assert row["status"] == rf.OK and row["items"] == 1 and row["new"] == 1
    assert net.count(f"https://{WWW}/robots.txt") == 1
    assert net.count(f"https://{WWW}/sitemap_products_1.xml") == 1


def test_www_robots_disallowing_the_sitemap_refuses_with_a_robots_detail() -> None:
    blocked = rf.HttpResponse(200, {}, "User-agent: *\nDisallow: /sitemap_products_1.xml\n")
    net = Net(handler_for(blocked))
    row = df.fetch_store(fetcher(net), REC, META, requests=80, raw_dir=None)
    assert row["status"] == rf.ROBOTS_DISALLOWED and "robots.txt disallows" in row["detail"]
    assert net.count(f"https://{WWW}/sitemap_products_1.xml") == 0


def test_www_robots_5xx_fails_closed_as_unreachable() -> None:
    net = Net(handler_for(rf.HttpResponse(503, {}, "")))
    row = df.fetch_store(fetcher(net), REC, META, requests=80, raw_dir=None)
    assert row["status"] == rf.ROBOTS_UNREACHABLE and "503" in row["detail"]
    assert net.count(f"https://{WWW}/sitemap_products_1.xml") == 0


def test_www_robots_crawl_delay_above_the_limit_refuses_and_a_small_one_sets_the_gap() -> None:
    big = rf.HttpResponse(200, {}, f"User-agent: *\nCrawl-delay: {int(rf.MAX_CRAWL_DELAY_S) + 1}\n")
    row = df.fetch_store(fetcher(Net(handler_for(big))), REC, META, requests=80, raw_dir=None)
    assert row["status"] == rf.ROBOTS_DISALLOWED and "Crawl-delay" in row["detail"]

    sleeps: list[float] = []
    small = rf.HttpResponse(200, {}, "User-agent: *\nCrawl-delay: 4\n")
    net = Net(handler_for(small))
    df.fetch_store(fetcher(net, sleeps), REC, META, requests=80, raw_dir=None)
    assert max(sleeps) == 4.0  # shared by bare and www: the bare product fetch waits it out too


def test_a_foreign_host_stays_refused_and_its_robots_is_never_fetched() -> None:
    net = Net(handler_for(ROBOTS, child_host="cdn.evil.example"))
    fx = fetcher(net)
    row = df.fetch_store(fx, REC, META, requests=80, raw_dir=None)
    assert row["status"] != rf.OK
    assert not any("evil.example" in u for u in net.urls)
    res = rf.FetchResult(slug="libas", status=rf.OK)
    assert fx._check_robots(REC, res)  # noqa: SLF001
    assert fx._page("https://cdn.libas.in/x.xml", res) is None  # noqa: SLF001
    assert res.status == rf.ROBOTS_DISALLOWED and "cdn.libas.in is not part of" in res.detail
    assert net.count("cdn.libas.in") == 0


def test_throttle_spaces_alternating_bare_and_www_requests_by_the_store_gap() -> None:
    clock = [0.0]
    stamps: list[float] = []

    def get(url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        stamps.append(clock[0])
        return ROBOTS

    def sleep(s: float) -> None:
        clock[0] += s

    th = rf.DomainThrottle(clock=lambda: clock[0], sleep=sleep)
    th.set_min_interval(DOM, 2.0)  # per-store override, set on the bare domain
    fx = rf.StoreFetcher(get, throttle=th, sleep=sleep, now=lambda: NOW)
    for host in (DOM, WWW, DOM, WWW):
        fx._fetch(f"https://{host}/robots.txt")  # noqa: SLF001
    assert [b - a for a, b in zip(stamps, stamps[1:], strict=False)] == [2.0, 2.0, 2.0]
    assert fx.requests_by_domain == {DOM: 2, WWW: 2}  # reporting stays per exact hostname


def _429_fetcher(raised: str) -> tuple[rf.StoreFetcher, list[float]]:
    """Fetcher whose every non-robots request is 429 Retry-After 5; returns it and its 429 waits."""
    waits: list[float] = []

    def get(url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return ROBOTS
        return rf.HttpResponse(429, {"retry-after": "5"}, "")

    th = rf.DomainThrottle(clock=lambda: 0.0, sleep=lambda s: None)
    fx = rf.StoreFetcher(get, throttle=th, sleep=waits.append, now=lambda: NOW)
    fx.stop_on_first_429.add(raised)
    return fx, waits


def test_stop_on_first_429_covers_the_www_host_and_the_bare_host_either_way() -> None:
    for raised, target in ((DOM, WWW), (WWW, DOM)):
        fx, waits = _429_fetcher(raised)
        res = rf.FetchResult(slug="libas", status=rf.OK)
        assert fx._check_robots(REC, res)  # noqa: SLF001
        assert fx._page(f"https://{target}/sitemap_products_1.xml", res) is None  # noqa: SLF001
        assert res.status == rf.RATE_LIMITED and waits == []  # stopped at once, no wait


def test_a_store_not_marked_stop_on_first_429_keeps_its_one_wait_on_www() -> None:
    fx, waits = _429_fetcher("other.example")
    res = rf.FetchResult(slug="libas", status=rf.OK)
    assert fx._check_robots(REC, res)  # noqa: SLF001
    assert fx._page(f"https://{WWW}/sitemap_products_1.xml", res) is None  # noqa: SLF001
    assert waits == [5.0] and res.status == rf.RATE_LIMITED  # one wait, then the 2nd 429 stops


def _routed_fetcher(
    routes: dict[str, rf.HttpResponse], default: rf.HttpResponse = ROBOTS
) -> tuple[rf.StoreFetcher, Net, list[float]]:
    """Fetcher over a fake net: robots.txt by exact URL (``routes``), everything else 200 ``{}``."""
    sleeps: list[float] = []

    def handler(url: str) -> rf.HttpResponse:
        if url in routes:
            return routes[url]
        return default if url.endswith("/robots.txt") else rf.HttpResponse(200, {}, "{}")

    net = Net(handler)
    th = rf.DomainThrottle(clock=lambda: 0.0, sleep=lambda s: None)
    return rf.StoreFetcher(net, throttle=th, sleep=sleeps.append, now=lambda: NOW), net, sleeps


def test_a_www_host_refused_for_crawl_delay_stays_refused_with_no_second_read() -> None:
    big = rf.HttpResponse(200, {}, f"User-agent: *\nCrawl-delay: {int(rf.MAX_CRAWL_DELAY_S) + 1}\n")
    fx, net, _ = _routed_fetcher({f"https://{WWW}/robots.txt": big})
    res = rf.FetchResult(slug="libas", status=rf.OK)
    assert fx._check_robots(REC, res)  # noqa: SLF001
    url = f"https://{WWW}/sitemap_products_1.xml"
    assert fx._page(url, res) is None and res.status == rf.ROBOTS_DISALLOWED  # noqa: SLF001
    assert "Crawl-delay" in res.detail
    seen = len(net.urls)
    res2 = rf.FetchResult(slug="libas", status=rf.OK)
    assert fx._page(url, res2) is None  # noqa: SLF001
    assert res2.status == rf.ROBOTS_DISALLOWED and "Crawl-delay" in res2.detail
    assert len(net.urls) == seen  # no second robots read and no request for the URL itself


def test_another_stores_cached_host_is_refused_even_though_its_robots_was_read() -> None:
    fx, net, _ = _routed_fetcher({})
    a = STORE_REGISTRY["libas"]
    res = rf.FetchResult(slug=a.slug, status=rf.OK)
    assert fx._check_robots(a, res)  # noqa: SLF001
    assert fx._page(f"https://{WWW}/a.xml", res) is not None  # noqa: SLF001  (A reads www)
    other = STORE_REGISTRY["snitch"]
    assert site_of(other) != site_of(a)
    res_b = rf.FetchResult(slug=other.slug, status=rf.OK)
    assert fx._check_robots(other, res_b)  # noqa: SLF001
    seen = len(net.urls)
    assert fx._page(f"https://{WWW}/x", res_b) is None  # noqa: SLF001
    assert res_b.status == rf.ROBOTS_DISALLOWED and "not part of the current store" in res_b.detail
    assert len(net.urls) == seen


def site_of(record: object) -> str:
    return rf.site_key(record.domain)  # type: ignore[attr-defined]


def test_look_alike_hosts_are_refused_and_only_the_real_alias_gets_a_robots_read() -> None:
    fx, net, _ = _routed_fetcher({})
    res = rf.FetchResult(slug="libas", status=rf.OK)
    assert fx._check_robots(REC, res)  # noqa: SLF001
    base = len(net.urls)
    for host in ("wwwlibas.in", "www.www.libas.in", "libas.in.evil.com", "libas.in."):
        r = rf.FetchResult(slug="libas", status=rf.OK)
        assert fx._page(f"https://{host}/x", r) is None, host  # noqa: SLF001
        assert r.status == rf.ROBOTS_DISALLOWED, host
    assert len(net.urls) == base  # not a single request, robots.txt included
    r = rf.FetchResult(slug="libas", status=rf.OK)
    assert fx._page("https://LIBAS.IN/x", r) is not None  # noqa: SLF001  (hostnames are lowercased)
    assert not any(u.endswith("/robots.txt") for u in net.urls[base:])  # bare robots already read
    assert fx._page("https://WWW.LIBAS.IN/x", r) is not None  # noqa: SLF001
    assert net.urls.count(f"https://{WWW}/robots.txt") == 1


def test_www_robots_401_403_429_fail_closed_with_no_wait_and_404_means_no_rules() -> None:
    for status in (401, 403, 429):
        fx, net, sleeps = _routed_fetcher(
            {f"https://{WWW}/robots.txt": rf.HttpResponse(status, {}, "")}
        )
        res = rf.FetchResult(slug="libas", status=rf.OK)
        assert fx._check_robots(REC, res)  # noqa: SLF001
        assert fx._page(f"https://{WWW}/x.xml", res) is None  # noqa: SLF001
        assert res.status == rf.ROBOTS_UNREACHABLE and str(status) in res.detail
        assert sleeps == [] and not any(u.endswith("/x.xml") for u in net.urls)
    fx, net, _ = _routed_fetcher({f"https://{WWW}/robots.txt": rf.HttpResponse(404, {}, "")})
    res = rf.FetchResult(slug="libas", status=rf.OK)
    assert fx._check_robots(REC, res)  # noqa: SLF001
    assert fx._page(f"https://{WWW}/x.xml", res) is not None  # noqa: SLF001
    assert res.status == rf.OK and net.count(f"https://{WWW}/x.xml") == 1


def test_the_www_robots_request_is_charged_to_the_store_budget() -> None:
    # Architect decision 2026-12-28: one cap for every request. Budget 5 = robots.txt (1) + sitemap
    # index (1) + www robots.txt (1) + www child (1) + one product (1).
    net = Net(handler_for(ROBOTS))
    row = df.fetch_store(fetcher(net), REC, META, requests=4, raw_dir=None)
    assert len(net.urls) == 4 and net.count("/products/h2.js") == 0  # one short: no product
    net = Net(handler_for(ROBOTS))
    row = df.fetch_store(fetcher(net), REC, META, requests=5, raw_dir=None)
    assert net.count(f"https://{WWW}/robots.txt") == 1
    assert net.count("/products/h2.js") == 1 and row["status"] == rf.OK and row["items"] == 1
