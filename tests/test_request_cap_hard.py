"""The per-store request budget is a hard cap: retries and redirect hops count and never exceed it.
Hermetic: fake HTTP, fake clock. robots.txt takes the first request (test_one_cap_per_store_run.py)."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
sys.path.insert(0, str(Path(__file__).parent))
import delta_fetch as df  # noqa: E402
import refresh_feed as rf  # noqa: E402
import refresh_index as ri  # noqa: E402
from incremental_build import load_feeds  # noqa: E402
from test_delta_fetch import (  # noqa: E402
    DOM,
    REC,
    ROBOTS,
    Net,
    _Emb,
    _prepare,
    _prev,
    fetcher,
    js_product,
    product_sitemap,
    sitemap_index,
)

from src.refresh import incremental as inc  # noqa: E402

LM = "2026-12-01T00:00:00+00:00"
PAGE = 3
CHILDREN = 3
POSITIONS: dict[str, dict[str, Any] | None] = {
    "crawl": None,
    "sitemap first": None,
    "delta": {"crawl": "complete", "next_page": 1, "handles": {"h1": ["1", LM, LM]}},
    "partial": {"crawl": "partial", "next_page": 2, "handles": {"h1": ["1", LM, ""]}},
    "capped": {"crawl": "sitemap", "next_page": 1, "handles": {"h1": ["1", LM, LM]}},
}


@pytest.fixture(autouse=True)
def small_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rf, "FEED_PAGE_SIZE", PAGE)


def _shop(url: str) -> rf.HttpResponse:
    """12 products over 3 sitemap children, pages of 3 and one collection."""
    if url.endswith("/sitemap.xml"):
        names = [f"sitemap_products_{i}.xml" for i in range(1, CHILDREN + 1)]
        return rf.HttpResponse(200, {}, sitemap_index(*names))
    if "sitemap_products_" in url:
        i = int(url.rsplit("_", 1)[1].split(".")[0])
        return rf.HttpResponse(200, {}, product_sitemap({f"h{n}": LM for n in range(i, 13, 3)}))
    if "/collections.json" in url:
        cols = [{"handle": "c", "products_count": 12}] if "page=1" in url else []
        return rf.HttpResponse(200, {}, json.dumps({"collections": cols}))
    if "/products/" in url:
        n = int(url.rsplit("/h", 1)[1].split(".")[0])
        return rf.HttpResponse(200, {}, json.dumps(js_product(n)))
    page = int(url.rsplit("page=", 1)[1])
    ids = [n for n in range(1, 13)][(page - 1) * PAGE : page * PAGE]
    items = [
        {"id": n, "handle": f"h{n}", "title": f"P{n}", "updated_at": LM, "variants": []}
        for n in ids
    ]
    return rf.HttpResponse(200, {}, json.dumps({"products": items}))


def _failing(kind: str, from_request: int) -> Callable[[str], rf.HttpResponse]:
    """The shop, but every budgeted answer from number ``from_request`` on is ``kind``."""
    seen = 0

    def handler(url: str) -> rf.HttpResponse:
        nonlocal seen
        if url.endswith("/robots.txt"):
            return ROBOTS
        seen += 1
        if seen < from_request:
            return _shop(url)
        if kind == "429":
            return rf.HttpResponse(429, {"retry-after": "1"}, "")
        if kind == "redirect":
            host = f"www.{DOM}" if f"//{DOM}" in url else DOM
            return rf.HttpResponse(301, {"location": f"https://{host}/{url.split('/', 3)[3]}"}, "")
        return rf.HttpResponse(int(kind), {}, "oops")

    return handler


def _budgeted(net: Net) -> int:
    return len([u for u in net.urls if not u.endswith("/robots.txt")])


@pytest.mark.parametrize("kind", ["429", "500", "503", "redirect"])
@pytest.mark.parametrize("position", POSITIONS)
def test_no_store_ever_sends_more_than_its_budget(position: str, kind: str) -> None:
    """Every budget from 1 to 10, with the trouble starting at every request inside it."""
    for budget in range(1, 11):
        for start in range(1, budget + 1):
            net = Net(_failing(kind, start))
            row = df.fetch_store(
                fetcher(net),
                REC,
                POSITIONS[position],
                budget,
                None,
                has_base_rows=position == "sitemap first",
            )
            where = f"budget {budget}, trouble from request {start}: {row['status']}"
            assert row["requests"] == len(net.urls) <= budget, where


@pytest.mark.parametrize("kind", ["429", "500", "redirect"])
def test_a_retry_with_no_request_left_is_neither_waited_for_nor_sent(kind: str) -> None:
    sleeps: list[float] = []
    net = Net(_failing(kind, 2))
    row = df.fetch_store(fetcher(net, sleeps), REC, None, 1 + 2, None)
    assert _budgeted(net) == 2
    assert row["status"] == df.PARTIAL and row["items"] == PAGE  # page 1 is kept
    assert row["meta"]["next_page"] == 2 and row["meta"]["crawl"] == "partial"
    gap_waits = len(net.urls) - 1  # the per-domain limiter only
    assert len(sleeps) <= gap_waits


@pytest.mark.parametrize("kind", ["429", "500", "redirect"])
def test_a_sitemap_cut_short_by_the_cap_is_incomplete_and_drops_nothing(
    tmp_path: Path, kind: str
) -> None:
    """Index + 3 children needs 4 requests: the 4th is trouble and there is no 5th."""
    net = Net(_failing(kind, 4))
    row = df.fetch_store(fetcher(net), REC, None, 1 + 4, tmp_path, has_base_rows=True)
    assert _budgeted(net) == 4
    assert not row.get("sitemap_complete") and row["meta"] is None
    assert not list(tmp_path.glob("*__sitemap.json.gz"))


@pytest.mark.parametrize("has_rows", [True, False], ids=["sitemap first", "crawl"])
def test_the_cap_alone_reads_as_partial(has_rows: bool) -> None:
    net = Net(_failing("redirect", 1))
    row = df.fetch_store(fetcher(net), REC, None, 2, None, has_base_rows=has_rows)
    assert row["status"] == df.PARTIAL and "budget of 2" in row["detail"]


@pytest.mark.parametrize("kind", ["500", "503"])
@pytest.mark.parametrize("has_rows", [True, False], ids=["sitemap first", "crawl"])
def test_a_server_error_with_nothing_fetched_is_a_failure_not_a_fresh_store(
    has_rows: bool, kind: str
) -> None:
    """``partial`` counts as fresh in the publish gate (refresh_index.FRESH_STATUSES)."""
    row = df.fetch_store(
        fetcher(Net(_failing(kind, 1))), REC, None, 1 + 1, None, has_base_rows=has_rows
    )
    assert row["status"] == rf.HTTP_ERROR and f"HTTP {kind}" in row["detail"]
    assert row["status"] not in ri.FRESH_STATUSES


@pytest.mark.parametrize("position", ["sitemap first", "delta"])
def test_a_failing_child_sitemap_still_alerts_at_the_cap(tmp_path: Path, position: str) -> None:
    net = Net(_failing("500", 3))  # index, child 1, then child 2 fails on the last request
    row = df.fetch_store(
        fetcher(net), REC, POSITIONS[position], 1 + 3, tmp_path, has_base_rows=position != "delta"
    )
    base = _prev(5)
    res = inc.build_incremental(load_feeds({"stores": [row]}, tmp_path), base, _prepare, _Emb())
    assert _budgeted(net) == 3 and row["status"] == rf.HTTP_ERROR
    assert [a["reason"] for a in res.report["sitemap_alerts"]] == ["sitemap_child_failed"]
    assert len(res.state.rows) == 5


@pytest.mark.parametrize(
    "location", ["https://evil.example/x", f"http://{DOM}/x", None], ids=["foreign", "http", "none"]
)
def test_a_refused_redirect_on_the_last_request_is_still_refused(location: str | None) -> None:
    def handler(url: str) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return ROBOTS
        return rf.HttpResponse(302, {"location": location} if location else {}, "")

    net = Net(handler)
    row = df.fetch_store(fetcher(net), REC, None, 1 + 1, None)
    assert _budgeted(net) == 1 and row["status"] == rf.REDIRECT_REFUSED


def test_a_redirect_loop_that_ends_on_the_last_request_is_still_refused() -> None:
    budget = 2 + 1 + rf.MAX_REDIRECTS  # robots.txt of both hosts, the page, its hops
    net = Net(_failing("redirect", 1))
    row = df.fetch_store(fetcher(net), REC, None, budget, None)
    assert len(net.urls) == budget and row["status"] == rf.REDIRECT_REFUSED


def test_a_retry_inside_the_budget_still_happens() -> None:
    answers = iter([rf.HttpResponse(429, {"retry-after": "1"}, "")])

    def handler(url: str) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return ROBOTS
        return next(answers, None) or _shop(url)

    net = Net(handler)
    row = df.fetch_store(fetcher(net), REC, None, 1 + 3, None)
    assert _budgeted(net) == 3 and row["items"] == 2 * PAGE


def test_a_fetch_without_a_budget_is_unchanged() -> None:
    """``StoreFetcher`` used on its own (no ``Budget``) has no cap."""
    res = rf.FetchResult(slug="x", status=rf.OK)
    assert res.request_cap is None


# request number, after robots.txt, of the first page or product request: the crawl positions start with a page, the
# others read the sitemap index and its three children first
FIRST_FETCH = {"partial": 1, "sitemap first": 5, "delta": 5, "capped": 5}


@pytest.mark.parametrize("kind", ["500", "503"])
@pytest.mark.parametrize("position", FIRST_FETCH)
def test_a_store_failing_before_anything_is_fetched_is_never_fresh(
    position: str, kind: str
) -> None:
    """With a saved position or a complete sitemap too: same verdict as with budget to spare."""
    at = FIRST_FETCH[position]
    for budget in (1 + at, 1 + at + 1, 40):  # no retry left, one retry left, all retries
        net = Net(_failing(kind, at))
        row = df.fetch_store(
            fetcher(net),
            REC,
            POSITIONS[position],
            budget,
            None,
            has_base_rows=position == "sitemap first",
        )
        assert len(net.urls) <= budget and row["items"] == 0
        assert row["status"] not in ri.FRESH_STATUSES, f"budget {budget}: {row['status']}"
        assert row["meta"] is None  # the previous position stays


def test_a_cap_without_a_store_failure_keeps_the_position() -> None:
    net = Net(_failing("redirect", 1))
    row = df.fetch_store(fetcher(net), REC, POSITIONS["partial"], 1 + 1, None)
    assert row["status"] == df.PARTIAL and row["meta"] == POSITIONS["partial"]


def test_a_network_error_with_nothing_fetched_keeps_the_position() -> None:
    def handler(url: str) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return ROBOTS
        raise rf.NetworkError("timed out")

    row = df.fetch_store(fetcher(Net(handler)), REC, POSITIONS["partial"], 5, None)
    assert row["status"] == df.PARTIAL and row["meta"] == POSITIONS["partial"]


def test_a_redirect_to_a_path_robots_txt_forbids_is_refused_at_the_cap() -> None:
    def handler(url: str) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return rf.HttpResponse(200, {}, "User-agent: *\nDisallow: /private\n")
        return rf.HttpResponse(302, {"location": f"https://{DOM}/private"}, "")

    net = Net(handler)
    row = df.fetch_store(fetcher(net), REC, None, 1 + 1, None)
    assert _budgeted(net) == 1 and row["status"] == rf.REDIRECT_REFUSED


def test_a_page_asked_for_after_the_cap_is_not_sent() -> None:
    net = Net(_failing("500", 99))
    fx = fetcher(net)
    res = rf.FetchResult(slug=REC.slug, status=rf.OK)
    assert fx._check_robots(REC, res)
    res.request_cap = res.requests
    assert fx._page(f"https://{DOM}/products.json?page=1", res) is None
    assert _budgeted(net) == 0 and res.status == rf.BUDGET_USED
