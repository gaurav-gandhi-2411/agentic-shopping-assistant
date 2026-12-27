"""A product changed after the crawl fetched it, but before the first sitemap-driven run, is refetched.

The first sitemap run used to record every date it saw as already seen. The position now keeps the
time of the crawl (``crawled_at``) for that one comparison. Hermetic: fake HTTP; the clock stands at
``NOW``, the time of the crawl, or at ``LATER``, the next day."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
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
LATER = NOW + timedelta(days=1)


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


def _run(net: Net, meta: dict | None, budget: int, raw: Path, when: datetime = LATER) -> dict:
    fx = fetcher(net)
    fx._now = lambda: when
    return df.fetch_store(fx, REC, meta, budget, raw)


def _fetched(net: Net) -> list[str]:
    return [u.rsplit("/", 1)[1] for u in net.urls if "/products/" in u]


def test_a_change_after_the_crawl_is_fetched_by_the_first_sitemap_run(tmp_path: Path) -> None:
    net = _shop({7: AFTER})
    row = _run(net, _crawl(tmp_path), 60, tmp_path)
    assert _fetched(net) == ["h7.js"] and row["changed"] == 1
    assert row["meta"]["handles"]["h7"][2] == AFTER

    again = _shop({7: AFTER})
    _run(again, row["meta"], 60, tmp_path)
    assert _fetched(again) == []  # once


def test_a_change_the_budget_did_not_reach_stays_queued(tmp_path: Path) -> None:
    meta = _crawl(tmp_path)
    changed = {7: AFTER, 9: AFTER}
    first = _shop(changed)
    row = _run(first, meta, 3, tmp_path)  # index, child, one product
    second = _shop(changed)
    _run(second, row["meta"], 60, tmp_path)
    assert sorted(_fetched(first) + _fetched(second)) == ["h7.js", "h9.js"]


def test_an_unchanged_store_is_not_refetched_after_the_crawl(tmp_path: Path) -> None:
    net = _shop({})
    row = _run(net, _crawl(tmp_path), 60, tmp_path)
    assert row["status"] == rf.OK and _fetched(net) == [] and not net.count("products.json")


def test_a_sitemap_that_dates_everything_now_goes_to_page_mode(tmp_path: Path) -> None:
    """36 of 38 stores on 2026-12-20: the date is the time of the request, so it says nothing. Their
    first sitemap run now refreshes in bulk pages; before, it refreshed nothing."""
    net = _shop(dict.fromkeys(range(1, N + 1), AFTER))
    row = _run(net, _crawl(tmp_path), 60, tmp_path)
    assert row["page_mode"] == "complete" and row["items"] == N and _fetched(net) == []


def test_a_position_saved_before_this_change_still_records_the_date_only(tmp_path: Path) -> None:
    meta = _crawl(tmp_path)
    del meta["crawled_at"]
    net = _shop({7: AFTER})
    row = _run(net, meta, 60, tmp_path)
    assert _fetched(net) == [] and row["baseline"] == N


def test_a_crawl_over_several_days_compares_with_its_first_day(tmp_path: Path) -> None:
    """h1 was fetched on day 1 and changed before the crawl ended on day 2."""
    one = df.fetch_store(fetcher(_shop({})), REC, None, 2, tmp_path)
    assert one["meta"]["crawl"] == "partial"
    two = _run(_shop({}), one["meta"], 60, tmp_path)
    assert two["meta"]["crawl"] == "complete"
    assert two["meta"]["crawled_at"] == one["meta"]["crawled_at"] == NOW.isoformat()
    net = _shop({1: AFTER})
    _run(net, two["meta"], 60, tmp_path, LATER + timedelta(days=1))
    assert _fetched(net) == ["h1.js"]


def test_an_older_date_is_still_recorded_on_the_first_sitemap_run(tmp_path: Path) -> None:
    """Dates without a time, or a store clock behind ours: from then on the store's own clock counts."""
    today = NOW.date().isoformat()
    first = _shop(dict.fromkeys(range(1, N + 1), today))
    row = _run(first, _crawl(tmp_path), 60, tmp_path, NOW + timedelta(minutes=5))
    assert _fetched(first) == [] and row["baseline"] == N
    assert {v[2] for v in row["meta"]["handles"].values()} == {today}
    net = _shop({**dict.fromkeys(range(1, N + 1), today), 7: LATER.date().isoformat()})
    _run(net, row["meta"], 60, tmp_path)
    assert _fetched(net) == ["h7.js"]


def _capped_shop(date: str, dates: dict[int, str] | None = None) -> Net:
    """The feed answers its page cap after two pages (20 products); the sitemap lists all
    ``N``, dated ``date`` except for ``dates``."""
    inner = _shop({}).handler

    def handler(url: str) -> rf.HttpResponse:
        if "sitemap_products_" in url:
            return rf.HttpResponse(
                200,
                {},
                product_sitemap({f"h{n}": (dates or {}).get(n, date) for n in range(1, N + 1)}),
            )
        if "/collections.json" in url:
            return rf.HttpResponse(200, {}, json.dumps({"collections": []}))
        if "/products.json" in url and int(url.rsplit("page=", 1)[1]) > 2:
            return rf.HttpResponse(400, {}, "Page * Limit exceeds the 25000 limit.")
        return inner(url)

    return Net(handler)


def test_a_page_capped_store_does_not_refetch_what_it_crawled_in_the_same_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(df, "PAGE_CAP_ITEMS", 20)
    net = _capped_shop(AFTER)
    row = df.fetch_store(fetcher(net), REC, None, 60, tmp_path)
    assert sorted(_fetched(net)) == sorted(
        f"h{n}.js" for n in range(21, N + 1)
    )  # the new ones only
    assert row["meta"]["crawl"] == "complete"


def test_a_page_capped_store_that_dates_everything_now_gets_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Changed products must not keep it sitemap-driven: that blocks page mode, and the same few
    products were refetched every day while the others never were."""
    monkeypatch.setattr(df, "PAGE_CAP_ITEMS", 20)
    meta, kinds = None, []
    for day in range(4):  # 3 feed requests + 2 sitemap + 1 collections, then a few products a day
        when = NOW + timedelta(days=day)
        net = _capped_shop((when + timedelta(minutes=1)).isoformat())
        row = _run(net, meta, 9, tmp_path, when)
        meta = row["meta"]
        kinds.append(meta["crawl"])
    assert kinds[0] == "sitemap" and kinds[-1] == "complete"
    assert set(meta["handles"]) == {f"h{n}" for n in range(1, N + 1)}


def test_a_change_during_a_page_capped_crawl_of_several_days_is_fetched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """h1 is crawled on day 1 and changes; day 2 meets the page cap and reads the sitemap."""
    monkeypatch.setattr(df, "PAGE_CAP_ITEMS", 20)
    one = _run(_capped_shop(BEFORE), None, 1, tmp_path, NOW)
    assert one["meta"]["crawl"] == "partial" and len(one["meta"]["handles"]) == 10
    net = _capped_shop(BEFORE, {1: AFTER})
    row = _run(net, one["meta"], 60, tmp_path)
    assert "h1.js" in _fetched(net) and row["meta"]["crawled_at"] == NOW.isoformat()


def test_a_newer_date_seen_in_the_crawl_run_is_fetched_by_the_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(df, "PAGE_CAP_ITEMS", 20)
    first = _capped_shop(BEFORE, {1: AFTER})
    row = _run(first, None, 60, tmp_path, NOW)
    assert "h1.js" not in _fetched(first) and row["meta"]["handles"]["h1"][2] == ""
    second = _capped_shop(BEFORE, {1: AFTER})
    _run(second, row["meta"], 60, tmp_path)
    assert _fetched(second) == ["h1.js"]


@pytest.mark.parametrize("crawl", ["partial", "sitemap", "complete"])
def test_an_old_position_is_never_given_a_crawl_time(tmp_path: Path, crawl: str) -> None:
    """Today's date on it would hide every change since its real crawl."""
    old = {"crawl": crawl, "next_page": 2, "handles": {"h1": ["1", BEFORE, ""]}}
    shop = _shop({}) if crawl == "partial" else _capped_shop(BEFORE)  # the latter has collections
    row = _run(shop, old, 60, tmp_path)
    assert row["meta"]["handles"] and "crawled_at" not in row["meta"]


def test_a_product_without_a_sitemap_date_is_not_refetched(tmp_path: Path) -> None:
    net = _shop({7: ""})
    row = _run(net, _crawl(tmp_path), 60, tmp_path)
    assert _fetched(net) == [] and row["changed"] == 0
