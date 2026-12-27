"""A product changed after the crawl fetched it, but before the first sitemap-driven run, is refetched.

The crawl used to store no date, so the first sitemap run recorded the product's new date as already
seen. Hermetic: fake HTTP; the clock stands at ``NOW``, the time of the crawl."""

from __future__ import annotations

import json
import sys
from datetime import timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
sys.path.insert(0, str(Path(__file__).parent))
import delta_fetch as df  # noqa: E402
import refresh_feed as rf  # noqa: E402
from test_delta_fetch import (  # noqa: E402
    NOW,
    REC,
    ROBOTS,
    Net,
    fetcher,
    js_product,
    product,
    product_sitemap,
    sitemap_index,
)

N = 30
BEFORE = (NOW - timedelta(days=9)).isoformat()
AFTER = (NOW + timedelta(hours=5)).isoformat()


@pytest.fixture(autouse=True)
def small_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rf, "FEED_PAGE_SIZE", 10)


def _shop(dates: dict[int, str]) -> Net:
    """``dates``: product number -> sitemap date (all others ``BEFORE``)."""

    def handler(url: str) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return ROBOTS
        if url.endswith("/sitemap.xml"):
            return rf.HttpResponse(200, {}, sitemap_index("sitemap_products_1.xml"))
        if "sitemap_products_" in url:
            listed = {f"h{n}": dates.get(n, BEFORE) for n in range(1, N + 1)}
            return rf.HttpResponse(200, {}, product_sitemap(listed))
        if "/products/" in url:
            n = int(url.rsplit("/h", 1)[1].split(".")[0])
            return rf.HttpResponse(200, {}, json.dumps(js_product(n)))
        page = int(url.rsplit("page=", 1)[1])
        items = [product(n) for n in range(1, N + 1)][(page - 1) * 10 : page * 10]
        return rf.HttpResponse(200, {}, json.dumps({"products": items}))

    return Net(handler)


def _crawl(tmp_path: Path) -> dict:
    row = df.fetch_store(fetcher(_shop({})), REC, None, 60, tmp_path)
    assert row["meta"]["crawl"] == "complete" and row["items"] == N
    return row["meta"]


def _fetched(net: Net) -> list[str]:
    return [u.rsplit("/", 1)[1] for u in net.urls if "/products/" in u]


def test_a_change_after_the_crawl_is_fetched_by_the_first_sitemap_run(tmp_path: Path) -> None:
    net = _shop({7: AFTER})
    row = df.fetch_store(fetcher(net), REC, _crawl(tmp_path), 60, tmp_path)
    assert _fetched(net) == ["h7.js"] and row["changed"] == 1
    assert row["meta"]["handles"]["h7"][2] == AFTER

    again = _shop({7: AFTER})
    df.fetch_store(fetcher(again), REC, row["meta"], 60, tmp_path)
    assert _fetched(again) == []  # once


def test_a_change_the_budget_did_not_reach_stays_queued(tmp_path: Path) -> None:
    meta = _crawl(tmp_path)
    changed = {7: AFTER, 9: AFTER}
    first = _shop(changed)
    row = df.fetch_store(fetcher(first), REC, meta, 3, tmp_path)  # index, child, one product
    second = _shop(changed)
    df.fetch_store(fetcher(second), REC, row["meta"], 60, tmp_path)
    assert sorted(_fetched(first) + _fetched(second)) == ["h7.js", "h9.js"]


def test_an_unchanged_store_is_not_refetched_after_the_crawl(tmp_path: Path) -> None:
    net = _shop({})
    row = df.fetch_store(fetcher(net), REC, _crawl(tmp_path), 60, tmp_path)
    assert row["status"] == rf.OK and _fetched(net) == [] and not net.count("products.json")


def test_a_sitemap_that_dates_everything_now_goes_to_page_mode(tmp_path: Path) -> None:
    """36 of 38 stores on 2026-12-20: the date is the time of the request, so it says nothing. Their
    first sitemap run now refreshes in bulk pages; before, it refreshed nothing."""
    net = _shop(dict.fromkeys(range(1, N + 1), AFTER))
    row = df.fetch_store(fetcher(net), REC, _crawl(tmp_path), 60, tmp_path)
    assert row["page_mode"] == "complete" and row["items"] == N and _fetched(net) == []


def test_a_position_saved_before_this_change_still_records_the_date_only(tmp_path: Path) -> None:
    meta = _crawl(tmp_path)
    meta["handles"] = {h: [v[0], v[1], ""] for h, v in meta["handles"].items()}
    net = _shop({7: AFTER})
    row = df.fetch_store(fetcher(net), REC, meta, 60, tmp_path)
    assert _fetched(net) == [] and row["baseline"] == N


def test_a_collection_product_carries_its_fetch_time_too(tmp_path: Path) -> None:
    """Collections without a sitemap: a refetched product gets a new time, never the old date."""

    def handler(url: str) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return ROBOTS
        if "/collections.json" in url:
            cols = [{"handle": "c", "products_count": 2}] if url.endswith("page=1") else []
            return rf.HttpResponse(200, {}, json.dumps({"collections": cols}))
        assert "/collections/c/products.json" in url, url
        return rf.HttpResponse(200, {}, json.dumps({"products": [product(1), product(2)]}))

    old = {"h1": ["1", "2026-01-01T00:00:00+00:00", BEFORE]}
    fx = fetcher(Net(handler))
    res = rf.FetchResult(slug=REC.slug, status=rf.OK, fetched_at=NOW.isoformat())
    assert fx._check_robots(REC, res)
    got = df.collections_store(fx, REC, {"handles": old}, res, df.Budget(20, res), [], {})
    assert {h: v[2] for h, v in got["handles"].items()} == {
        "h1": NOW.isoformat(),
        "h2": NOW.isoformat(),
    }
