"""Redirects: ``urllib_get`` never follows one; ``StoreFetcher`` follows a 3xx only to https on the
store's own domain or its www alias, with that host's robots.txt read and allowing the target,
at most MAX_REDIRECTS hops. Anything else stops the store as ``redirect_refused``. Hermetic: fake
HTTP and clock, a fake urllib handler for the client test, no network."""

from __future__ import annotations

import http.client
import io
import sys
import urllib.request
import urllib.response
from email.message import Message
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
sys.path.insert(0, str(Path(__file__).parent))
import dead_link_sample as dl  # noqa: E402
import delta_fetch as df  # noqa: E402
import refresh_feed as rf  # noqa: E402
from test_delta_fetch import DOM, REC, ROBOTS, Net, fetcher  # noqa: E402

WWW = f"www.{DOM}"
EVIL = "cdn.evil.example"
META = {"crawl": "complete", "next_page": 1, "handles": {}}


def redir(location: str | None, status: int = 301) -> rf.HttpResponse:
    return rf.HttpResponse(status, {} if location is None else {"location": location}, "")


def world(routes: dict[str, rf.HttpResponse], sleeps: list[float] | None = None):
    """Fetcher over a fake net: exact-URL ``routes``; robots.txt allows everything and any other
    URL answers 200 ``ok`` unless routed."""

    def handler(url: str) -> rf.HttpResponse:
        if url in routes:
            return routes[url]
        return ROBOTS if url.endswith("/robots.txt") else rf.HttpResponse(200, {}, "ok")

    net = Net(handler)
    return fetcher(net, sleeps), net


def started(fx: rf.StoreFetcher) -> rf.FetchResult:
    res = rf.FetchResult(slug=REC.slug, status=rf.OK)
    assert fx._check_robots(REC, res)  # noqa: SLF001
    return res


def page(fx: rf.StoreFetcher, url: str, res: rf.FetchResult) -> rf.HttpResponse | None:
    return fx._page(url, res)  # noqa: SLF001


def test_redirect_to_a_foreign_host_is_refused_and_nothing_is_sent_there() -> None:
    fx, net = world({f"https://{DOM}/x": redir(f"https://{EVIL}/x")})
    res = started(fx)
    assert page(fx, f"https://{DOM}/x", res) is None
    assert res.status == rf.REDIRECT_REFUSED
    assert f"{DOM} -> {EVIL}" in res.detail and "www alias" in res.detail
    assert not any("evil" in u for u in net.urls)  # not the page, not its robots.txt


def test_a_foreign_redirect_stops_the_store_in_a_delta_run_and_it_is_carried_over() -> None:
    fx, net = world({f"https://{DOM}/sitemap.xml": redir(f"https://{EVIL}/sitemap.xml", 302)})
    row = df.fetch_store(fx, REC, META, requests=80, raw_dir=None)
    assert row["status"] == rf.REDIRECT_REFUSED and row["meta"] is None
    assert f"{DOM} -> {EVIL}" in row["detail"] and "[/sitemap.xml]" in row["detail"]
    assert not any("evil" in u for u in net.urls)


def test_bare_to_www_is_followed_after_reading_www_robots_through_one_shared_throttle() -> None:
    sleeps: list[float] = []
    fx, net = world({f"https://{DOM}/x": redir(f"https://{WWW}/x", 308)}, sleeps)
    res = started(fx)
    resp = page(fx, f"https://{DOM}/x", res)
    assert resp is not None and resp.status == 200 and res.status == rf.OK
    assert net.urls == [
        f"https://{DOM}/robots.txt",
        f"https://{DOM}/x",
        f"https://{WWW}/robots.txt",
        f"https://{WWW}/x",
    ]
    assert res.requests == 1 + 2  # store robots, the redirected request, the followed one
    assert sleeps == [1.0, 1.0, 1.0]  # bare and www share the 1 request/s budget


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_every_redirect_status_is_handled(status: int) -> None:
    fx, net = world({f"https://{DOM}/x": redir(f"https://{WWW}/x", status)})
    res = started(fx)
    assert page(fx, f"https://{DOM}/x", res) is not None and net.count(f"https://{WWW}/x") == 1


def test_www_robots_disallowing_the_target_refuses_and_the_target_is_not_requested() -> None:
    blocked = rf.HttpResponse(200, {}, "User-agent: *\nDisallow: /private\n")
    fx, net = world(
        {
            f"https://{DOM}/private/x": redir(f"https://{WWW}/private/x"),
            f"https://{WWW}/robots.txt": blocked,
        }
    )
    res = started(fx)
    assert page(fx, f"https://{DOM}/private/x", res) is None
    assert res.status == rf.REDIRECT_REFUSED and "robots.txt disallows /private/x" in res.detail
    assert (
        net.count(f"https://{WWW}/private/x") == 0 and net.count(f"https://{WWW}/robots.txt") == 1
    )


def test_www_robots_that_cannot_be_read_refuses_the_redirect_fail_closed() -> None:
    fx, net = world(
        {
            f"https://{DOM}/x": redir(f"https://{WWW}/x"),
            f"https://{WWW}/robots.txt": rf.HttpResponse(503, {}, ""),
        }
    )
    res = started(fx)
    assert page(fx, f"https://{DOM}/x", res) is None
    assert res.status == rf.REDIRECT_REFUSED and "503" in res.detail
    assert net.count(f"https://{WWW}/x") == 0


def test_same_host_redirect_to_a_disallowed_path_is_refused() -> None:
    fx, net = world(
        {
            f"https://{DOM}/robots.txt": rf.HttpResponse(
                200, {}, "User-agent: *\nDisallow: /cart\n"
            ),
            f"https://{DOM}/x": redir("/cart/y"),
        }
    )
    res = started(fx)
    assert page(fx, f"https://{DOM}/x", res) is None
    assert res.status == rf.REDIRECT_REFUSED and "disallows /cart/y" in res.detail
    assert net.count("/cart/y") == 0


@pytest.mark.parametrize(
    ("location", "expected"),
    [
        ("/moved/x", f"https://{DOM}/moved/x"),  # absolute path
        ("moved/x", f"https://{DOM}/a/moved/x"),  # relative to /a/b
        ("../moved/x", f"https://{DOM}/moved/x"),
        (f"//{WWW}/moved/x", f"https://{WWW}/moved/x"),  # scheme-relative stays https
        (f"https://{DOM.upper()}/moved/x", f"https://{DOM.upper()}/moved/x"),  # host case
    ],
)
def test_relative_and_scheme_relative_locations_are_resolved_against_the_request(
    location: str, expected: str
) -> None:
    fx, net = world({f"https://{DOM}/a/b": redir(location)})
    res = started(fx)
    assert page(fx, f"https://{DOM}/a/b", res) is not None
    assert res.status == rf.OK and net.urls[-1] == expected


@pytest.mark.parametrize("location", [None, "", "   "])
def test_a_redirect_without_a_location_is_refused(location: str | None) -> None:
    fx, _ = world({f"https://{DOM}/x": redir(location)})
    res = started(fx)
    assert page(fx, f"https://{DOM}/x", res) is None
    assert res.status == rf.REDIRECT_REFUSED and "without a Location" in res.detail


def test_a_plain_http_target_is_refused_without_a_request() -> None:
    fx, net = world({f"https://{DOM}/x": redir(f"http://{DOM}/x")})
    res = started(fx)
    before = len(net.urls)
    assert page(fx, f"https://{DOM}/x", res) is None
    assert res.status == rf.REDIRECT_REFUSED and "not https" in res.detail
    assert len(net.urls) == before + 1  # only the redirected request itself


def test_redirect_loop_stops_at_the_hop_cap() -> None:
    fx, net = world(
        {
            f"https://{DOM}/x": redir(f"https://{WWW}/x"),
            f"https://{WWW}/x": redir(f"https://{DOM}/x"),
        }
    )
    res = started(fx)
    assert page(fx, f"https://{DOM}/x", res) is None
    assert (
        res.status == rf.REDIRECT_REFUSED
        and f"more than {rf.MAX_REDIRECTS} redirects" in res.detail
    )
    assert net.count("/x") == rf.MAX_REDIRECTS + 1  # the original and MAX_REDIRECTS followed hops
    assert res.requests == 1 + rf.MAX_REDIRECTS + 1  # every hop is a counted request


def test_a_chain_within_the_cap_is_followed_to_its_end() -> None:
    fx, _ = world(
        {
            f"https://{DOM}/a": redir("/b"),
            f"https://{DOM}/b": redir(f"https://{WWW}/c"),
            f"https://{WWW}/c": redir("/d"),
        }
    )
    res = started(fx)
    resp = page(fx, f"https://{DOM}/a", res)
    assert resp is not None and resp.status == 200  # 3 hops: exactly the cap


@pytest.mark.parametrize(
    "target",
    [
        "https://wwwlibas.in/x",
        "https://www.www.libas.in/x",
        "https://libas.in.evil.com/x",
        "https://libas.in./x",
        "https://cdn.libas.in/x",
        "https://libas.in:8443/x",
        "https://libas.in@evil.com/x",
        "https://evil.com@libas.in/x",
        "https://evil.com\\@libas.in/x",
        "ftp://libas.in/x",
        "javascript:alert(1)",
    ],
)
def test_look_alike_and_odd_targets_are_refused_with_no_request(target: str) -> None:
    fx, net = world({f"https://{DOM}/x": redir(target)})
    res = started(fx)
    before = len(net.urls)
    assert page(fx, f"https://{DOM}/x", res) is None, target
    assert res.status == rf.REDIRECT_REFUSED, target
    assert len(net.urls) == before + 1, target  # no robots read, no request to the target


def test_429_after_a_followed_redirect_obeys_stop_on_first_429_for_the_site() -> None:
    sleeps: list[float] = []
    fx, net = world(
        {
            f"https://{DOM}/x": redir(f"https://{WWW}/x"),
            f"https://{WWW}/x": rf.HttpResponse(429, {"retry-after": "5"}, ""),
        },
        sleeps,
    )
    fx.stop_on_first_429.add(DOM)  # registered on the bare domain, the 429 comes from www
    res = started(fx)
    assert page(fx, f"https://{DOM}/x", res) is None
    assert res.status == rf.RATE_LIMITED and 5.0 not in sleeps
    assert net.count(f"https://{WWW}/x") == 1  # no retry


def test_429_after_a_followed_redirect_keeps_the_one_wait_for_other_stores() -> None:
    sleeps: list[float] = []
    state = {"n": 0}

    def handler(url: str) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return ROBOTS
        if url == f"https://{DOM}/x":
            return redir(f"https://{WWW}/x")
        state["n"] += 1
        return (
            rf.HttpResponse(429, {"retry-after": "5"}, "")
            if state["n"] == 1
            else rf.HttpResponse(200, {}, "ok")
        )

    net = Net(handler)
    fx = fetcher(net, sleeps)
    res = started(fx)
    resp = page(fx, f"https://{DOM}/x", res)
    assert resp is not None and resp.status == 200 and 5.0 in sleeps
    assert res.rate_limit_retries == 1


def test_a_5xx_after_a_followed_redirect_uses_the_normal_retry_policy() -> None:
    state = {"n": 0}

    def handler(url: str) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return ROBOTS
        if url == f"https://{DOM}/x":
            return redir(f"https://{WWW}/x")
        state["n"] += 1
        return rf.HttpResponse(502, {}, "") if state["n"] == 1 else rf.HttpResponse(200, {}, "ok")

    sleeps: list[float] = []
    fx = fetcher(Net(handler), sleeps)
    res = started(fx)
    resp = page(fx, f"https://{DOM}/x", res)
    assert resp is not None and resp.status == 200 and rf.BACKOFF_BASE_S in sleeps


# --- robots.txt itself ---------------------------------------------------------------------------


def test_robots_redirect_within_the_site_is_followed_and_is_the_rules_of_the_original_host() -> (
    None
):
    www_rules = rf.HttpResponse(200, {}, "User-agent: *\nDisallow: /private\n")
    fx, net = world(
        {
            f"https://{DOM}/robots.txt": redir(f"https://{WWW}/robots.txt"),
            f"https://{WWW}/robots.txt": www_rules,
        }
    )
    res = rf.FetchResult(slug=REC.slug, status=rf.OK)
    assert fx._check_robots(REC, res)  # noqa: SLF001
    assert res.requests == 1  # the robots read (and its hop) stay uncounted beyond the usual one
    assert net.urls == [f"https://{DOM}/robots.txt", f"https://{WWW}/robots.txt"]
    ok, why = fx.robots_allows(f"https://{DOM}/private/x")
    assert not ok and "disallows" in why
    assert fx.robots_allows(f"https://{DOM}/open")[0]


def test_robots_redirect_to_a_foreign_site_fails_closed_as_redirect_refused() -> None:
    fx, net = world({f"https://{DOM}/robots.txt": redir(f"https://{EVIL}/robots.txt")})
    res = rf.FetchResult(slug=REC.slug, status=rf.OK)
    assert not fx._check_robots(REC, res)  # noqa: SLF001
    assert res.status == rf.REDIRECT_REFUSED and f"{DOM} -> {EVIL}" in res.detail
    assert net.urls == [f"https://{DOM}/robots.txt"]


@pytest.mark.parametrize(
    "location", [None, f"https://{DOM}/pages/other", "http://libas.in/robots.txt"]
)
def test_robots_redirect_without_location_or_to_another_path_or_http_is_refused(
    location: str | None,
) -> None:
    fx, _ = world({f"https://{DOM}/robots.txt": redir(location)})
    res = rf.FetchResult(slug=REC.slug, status=rf.OK)
    assert not fx._check_robots(REC, res)  # noqa: SLF001
    assert res.status == rf.REDIRECT_REFUSED


def test_robots_redirect_loop_stops_at_the_hop_cap() -> None:
    fx, net = world(
        {
            f"https://{DOM}/robots.txt": redir(f"https://{WWW}/robots.txt"),
            f"https://{WWW}/robots.txt": redir(f"https://{DOM}/robots.txt"),
        }
    )
    res = rf.FetchResult(slug=REC.slug, status=rf.OK)
    assert not fx._check_robots(REC, res)  # noqa: SLF001
    assert res.status == rf.REDIRECT_REFUSED and "more than" in res.detail
    assert len(net.urls) == rf.MAX_REDIRECTS + 1


# --- the HTTP client itself ----------------------------------------------------------------------


class _FakeHttps(urllib.request.HTTPSHandler):
    """Answers libas.in with a 302 to a foreign host and anything else with 200; records opens."""

    def __init__(self) -> None:
        super().__init__()
        self.opened: list[str] = []

    def https_open(self, req: urllib.request.Request) -> urllib.response.addinfourl:  # type: ignore[override]
        self.opened.append(req.full_url)
        headers = Message()
        if req.full_url.startswith(f"https://{DOM}/"):
            headers["Location"] = f"https://{EVIL}/landing"
            resp = urllib.response.addinfourl(io.BytesIO(b"moved"), headers, req.full_url, 302)
            resp.msg = "Found"  # type: ignore[attr-defined]
        else:
            resp = urllib.response.addinfourl(io.BytesIO(b"landed"), headers, req.full_url, 200)
            resp.msg = "OK"  # type: ignore[attr-defined]
        return resp


def test_urllib_get_returns_the_3xx_and_never_opens_the_redirect_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeHttps()
    monkeypatch.setattr(rf, "_OPENER", urllib.request.build_opener(rf._NoRedirect, fake))  # noqa: SLF001
    resp = rf.urllib_get(f"https://{DOM}/x", {}, 1.0)
    assert resp.status == 302 and resp.headers["location"] == f"https://{EVIL}/landing"
    assert resp.body == "moved"
    assert fake.opened == [f"https://{DOM}/x"]  # the foreign landing page was never requested


def test_the_same_fake_with_urllibs_default_redirect_handler_would_follow() -> None:
    """Control: proves the fake above can see a followed redirect, so the test above means it."""
    fake = _FakeHttps()
    opener = urllib.request.build_opener(urllib.request.HTTPRedirectHandler, fake)
    with opener.open(urllib.request.Request(f"https://{DOM}/x"), timeout=1.0) as resp:
        assert resp.status == 200
    assert fake.opened == [f"https://{DOM}/x", f"https://{EVIL}/landing"]


# --- dead-link sampler (a caller that used to rely on urllib following redirects) ----------------


def _sample_get(routes: dict[str, rf.HttpResponse]):
    urls: list[str] = []

    def get(url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        urls.append(url)
        if url in routes:
            return routes[url]
        return ROBOTS if url.endswith("/robots.txt") else rf.HttpResponse(200, {}, "page")

    return get, urls


def _check(routes: dict[str, rf.HttpResponse], path: str = "/products/a"):
    get, urls = _sample_get(routes)
    clock = [0.0]

    def sleep(s: float) -> None:
        clock[0] += s

    th = rf.DomainThrottle(clock=lambda: clock[0], sleep=sleep)
    sample = [{"store": "libas", "article_id": "1", "url": f"https://{DOM}{path}"}]
    return dl.check(sample, get, th), urls


def test_dead_link_check_follows_a_same_site_redirect_and_reports_the_final_status() -> None:
    out, urls = _check(
        {
            f"https://{DOM}/products/a": redir(f"https://{WWW}/products/a"),
            f"https://{WWW}/products/a": rf.HttpResponse(404, {}, ""),
        }
    )
    assert out["status_counts"] == {"404": 1} and len(out["dead"]) == 1
    assert f"https://{WWW}/robots.txt" in urls  # the alias's robots.txt was read first


def test_dead_link_check_refuses_a_foreign_redirect_and_does_not_count_it_as_dead() -> None:
    out, urls = _check({f"https://{DOM}/products/a": redir(f"https://{EVIL}/landing")})
    assert out["status_counts"] == {"redirect_refused": 1} and out["dead"] == []
    assert not any("evil" in u for u in urls)


def test_dead_link_check_refuses_a_redirect_the_alias_robots_disallows() -> None:
    out, urls = _check(
        {
            f"https://{DOM}/products/a": redir(f"https://{WWW}/products/a"),
            f"https://{WWW}/robots.txt": rf.HttpResponse(
                200, {}, "User-agent: *\nDisallow: /products\n"
            ),
        }
    )
    assert out["status_counts"] == {"redirect_refused": 1}
    assert f"https://{WWW}/products/a" not in urls


def test_dead_link_check_treats_a_robots_redirect_to_a_foreign_host_as_unreadable() -> None:
    out, urls = _check({f"https://{DOM}/robots.txt": redir(f"https://{EVIL}/robots.txt")})
    assert out["status_counts"] == {"robots_unreadable": 1}
    assert not any("evil" in u for u in urls) and f"https://{DOM}/products/a" not in urls


def test_dead_link_check_follows_a_same_site_robots_redirect() -> None:
    out, urls = _check(
        {
            f"https://{DOM}/robots.txt": redir(f"https://{WWW}/robots.txt"),
            f"https://{WWW}/robots.txt": rf.HttpResponse(
                200, {}, "User-agent: *\nDisallow: /products\n"
            ),
        }
    )
    assert out["status_counts"] == {"robots_disallow": 1}


def test_dead_link_check_redirect_loop_is_refused_at_the_hop_cap() -> None:
    out, _ = _check(
        {
            f"https://{DOM}/products/a": redir(f"https://{WWW}/products/a"),
            f"https://{WWW}/products/a": redir(f"https://{DOM}/products/a"),
        }
    )
    assert out["status_counts"] == {"redirect_refused": 1}


# --- unsendable URLs: quoted when followed, and never fatal for the run ----------------------------


@pytest.mark.parametrize(
    ("location", "expected"),
    [
        ("/a b", f"https://{DOM}/a%20b"),
        (f"https://{DOM}/collections/caf\u00e9", f"https://{DOM}/collections/caf%C3%A9"),
        ("/c?q=caf\u00e9 x", f"https://{DOM}/c?q=caf%C3%A9%20x"),
        ("/already%C3%A9/ok", f"https://{DOM}/already%C3%A9/ok"),  # no double quoting
    ],
)
def test_spaces_and_non_ascii_in_a_same_site_location_are_quoted_then_followed(
    location: str, expected: str
) -> None:
    fx, net = world({f"https://{DOM}/x": redir(location)})
    res = started(fx)
    assert page(fx, f"https://{DOM}/x", res) is not None and res.status == rf.OK
    assert net.urls[-1] == expected


class _Boom(urllib.request.HTTPSHandler):
    """Raises ``exc`` for URLs containing ``bad`` (a robots.txt always answers 200), else 200."""

    def __init__(self, exc: Exception, bad: str) -> None:
        super().__init__()
        self.exc, self.bad = exc, bad

    def https_open(self, req: urllib.request.Request) -> urllib.response.addinfourl:  # type: ignore[override]
        url = req.full_url
        if self.bad in url and not url.endswith("/robots.txt"):
            raise self.exc
        body = b"User-agent: *\nAllow: /\n" if url.endswith("/robots.txt") else b"{}"
        resp = urllib.response.addinfourl(io.BytesIO(body), Message(), url, 200)
        resp.msg = "OK"  # type: ignore[attr-defined]
        return resp


BOOMS = [
    http.client.InvalidURL("nonnumeric port"),
    UnicodeEncodeError("ascii", "\u00e9", 0, 1, "ordinal not in range"),
    http.client.BadStatusLine("x"),
]


@pytest.mark.parametrize("exc", BOOMS, ids=lambda e: type(e).__name__)
def test_urllib_get_maps_unsendable_url_errors_to_network_error(
    monkeypatch: pytest.MonkeyPatch, exc: Exception
) -> None:
    monkeypatch.setattr(
        rf, "_OPENER", urllib.request.build_opener(rf._NoRedirect, _Boom(exc, "/x"))
    )  # noqa: SLF001
    with pytest.raises(rf.NetworkError):
        rf.urllib_get(f"https://{DOM}/x", {}, 1.0)


@pytest.mark.parametrize("exc", BOOMS, ids=lambda e: type(e).__name__)
def test_one_unsendable_url_stops_one_store_and_the_run_continues(
    monkeypatch: pytest.MonkeyPatch, exc: Exception
) -> None:
    monkeypatch.setattr(rf, "_OPENER", urllib.request.build_opener(rf._NoRedirect, _Boom(exc, DOM)))  # noqa: SLF001
    clock = [0.0]
    monkeypatch.setattr(
        rf, "GLOBAL_THROTTLE", rf.DomainThrottle(clock=lambda: clock[0], sleep=lambda s: None)
    )
    out = df.run(["libas", "snitch"], {}, min_gap_s=1.0, sleep=lambda s: None)
    first, second = out["stores"]
    assert first["slug"] == "libas" and first["status"] == rf.NETWORK_ERROR
    assert second["slug"] == "snitch" and second["requests"] > 0  # the run went on to it


def test_dead_link_check_survives_an_unsendable_url_and_checks_the_next_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    boom = _Boom(http.client.InvalidURL("bad"), "/products/bad")
    monkeypatch.setattr(rf, "_OPENER", urllib.request.build_opener(rf._NoRedirect, boom))  # noqa: SLF001
    clock = [0.0]
    th = rf.DomainThrottle(clock=lambda: clock[0], sleep=lambda s: None)
    sample = [
        {"store": "libas", "article_id": "1", "url": f"https://{DOM}/products/bad"},
        {"store": "libas", "article_id": "2", "url": f"https://{DOM}/products/ok"},
    ]
    out = dl.check(sample, rf.urllib_get, th)
    assert [r["status"] for r in out["rows"]] == ["network_error", "200"]
