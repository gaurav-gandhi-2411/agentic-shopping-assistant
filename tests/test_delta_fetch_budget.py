"""delta_fetch (run C follow-up): sitemap-lastmod baseline kept apart from product updated_at, ONE
shared per-store request budget, sitemap_product_count, collection order and early stop.
Hermetic: fake HTTP, no network."""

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
    REC,
    ROBOTS,
    Net,
    delta_handler,
    fetcher,
    js_product,
    paged_handler,
    product,
    product_sitemap,
    sitemap_index,
)

PAGE = 10
UPDATED = "2026-10-01T00:00:00+00:00"  # product updated_at in the state
LASTMOD = "2026-11-20T08:00:00+00:00"  # the sitemap's own clock: later than updated_at everywhere


@pytest.fixture
def small_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rf, "FEED_PAGE_SIZE", PAGE)


def test_first_delta_run_records_the_lastmod_baseline_and_fetches_nothing_then_one_changed() -> (
    None
):
    """Run C: sitemap lastmod was compared with product updated_at, so ~every product looked changed
    (daivik 2,644 of ~2,645). A state written before the baseline existed has two slots."""
    handles = {f"h{i}": [str(i), UPDATED] for i in range(1, 101)}  # crawl-written: no lastmod slot
    meta = {"crawl": "complete", "next_page": 1, "handles": handles}
    sitemap = {f"h{i}": LASTMOD for i in range(1, 101)}  # != updated_at everywhere

    net1 = Net(delta_handler(sitemap))
    row1 = df.fetch_store(fetcher(net1), REC, meta, requests=80, raw_dir=None)
    assert (row1["new"], row1["changed"], row1["gone"], row1["baseline"]) == (0, 0, 0, 100)
    assert net1.count("/products/") == 0 and row1["status"] == rf.OK and row1["items"] == 0
    assert row1["sitemap_product_count"] == 100
    assert all(v[2] == LASTMOD and v[1] == UPDATED for v in row1["meta"]["handles"].values())

    moved = {**sitemap, "h7": "2026-12-01T00:00:00+00:00"}  # one lastmod moves
    net2 = Net(delta_handler(moved))
    row2 = df.fetch_store(fetcher(net2), REC, row1["meta"], requests=80, raw_dir=None)
    assert (row2["new"], row2["changed"], row2["baseline"]) == (0, 1, 0)
    assert [u for u in net2.urls if "/products/" in u] == [f"https://{REC.domain}/products/h7.js"]
    assert row2["meta"]["handles"]["h7"][2] == "2026-12-01T00:00:00+00:00"

    net3 = Net(delta_handler(moved))  # nothing moved since: nothing to fetch again
    row3 = df.fetch_store(fetcher(net3), REC, row2["meta"], requests=80, raw_dir=None)
    assert row3["changed"] == 0 and net3.count("/products/") == 0


def test_first_delta_run_fetches_only_handles_new_to_the_state() -> None:
    meta = {
        "crawl": "complete",
        "next_page": 1,
        "handles": {"h1": ["1", UPDATED], "h2": ["2", UPDATED]},
    }
    net = Net(delta_handler({"h1": LASTMOD, "h2": LASTMOD, "h3": LASTMOD}))
    row = df.fetch_store(fetcher(net), REC, meta, requests=80, raw_dir=None)
    assert (row["new"], row["changed"], row["baseline"]) == (1, 0, 2)
    assert [u.rsplit("/", 1)[1] for u in net.urls if "/products/" in u] == ["h3.js"]


def test_crawl_budget_counts_requests_not_pages() -> None:
    feed = rf.FEED_PAGE_SIZE
    net = Net(paged_handler(feed * 20))
    row = df.fetch_store(fetcher(net), REC, None, requests=1 + 2 + 5, raw_dir=None)
    assert net.count("page=") == 5 and row["status"] == df.PARTIAL and row["items"] == 5 * feed


@pytest.mark.usefixtures("per_handle_only")
def test_one_budget_is_shared_by_sitemap_and_product_requests() -> None:
    sm = {f"h{i}": LASTMOD for i in range(1, 31)}
    sm.update({f"h{i}": LASTMOD for i in range(91, 101)})  # 10 new handles
    meta = {
        "crawl": "complete",
        "next_page": 1,
        "handles": {f"h{i}": [str(i), UPDATED, LASTMOD] for i in range(1, 31)},
    }
    net = Net(delta_handler(sm))
    row = df.fetch_store(
        fetcher(net), REC, meta, requests=1 + 2 + 4, raw_dir=None
    )  # robots, sitemap 2, 4 products
    assert net.count("/products/") == 4 and row["remaining"] == 6 and row["status"] == df.PARTIAL


def test_collections_share_the_budget_with_discovery_and_are_read_biggest_first(
    small_pages: None,
) -> None:
    cols = {"small": range(1, 4), "big": range(10, 40), "mid": range(40, 55)}

    def handler(url: str) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return ROBOTS
        if url.endswith("/sitemap.xml"):
            return rf.HttpResponse(200, {}, sitemap_index())  # empty: the collections take over
        if "/collections.json" in url:
            listing = [
                {"handle": "small", "products_count": 3},
                {"handle": "zero", "products_count": 0},
                {"handle": "big", "products_count": 30},
                {"handle": "mid", "products_count": 15},
            ]
            return rf.HttpResponse(200, {}, json.dumps({"collections": listing}))
        name = url.split("/collections/")[1].split("/")[0]
        page = int(url.rsplit("page=", 1)[1])
        ids = list(cols[name])[(page - 1) * PAGE : page * PAGE]
        return rf.HttpResponse(200, {}, json.dumps({"products": [product(n) for n in ids]}))

    net = Net(handler)
    meta = {"crawl": "collections", "next_page": 1, "handles": {}}
    # robots 1 + sitemap 1 + discovery 1 + 2 collection pages = 5
    row = df.fetch_store(fetcher(net), REC, meta, requests=5, raw_dir=None)
    assert net.count("/collections.json") == 1 and net.count("/collections/") == 2
    assert all("/collections/big/" in u for u in net.urls if "/collections/" in u)  # biggest first
    assert row["meta"]["coll"]["names"] == ["big", "mid", "small"]  # sorted, "zero" skipped
    assert row["requests"] == 5


def test_collection_pass_stops_when_the_last_three_collections_each_added_under_five(
    small_pages: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Capped store (state ``sitemap``): the first three collections add 0, 0 and 3 unknown products,
    so the fourth (which would add 27) is never read; those 27 cost one product request each."""
    monkeypatch.setattr(df, "COLL_STALL_PASSES", 3)
    total = 130
    cols = {"cA": range(1, 51), "cB": range(51, 101), "cC": range(101, 104), "cD": range(104, 131)}
    counts = {"cA": 50, "cB": 50, "cC": 40, "cD": 30}

    def handler(url: str) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return ROBOTS
        if url.endswith("/sitemap.xml"):
            return rf.HttpResponse(200, {}, sitemap_index("sitemap_products_1.xml"))
        if "sitemap_products_1.xml" in url:
            return rf.HttpResponse(
                200, {}, product_sitemap({f"h{n}": LASTMOD for n in range(1, total + 1)})
            )
        if "/collections.json" in url:
            listing = [{"handle": h, "products_count": c} for h, c in counts.items()]
            return rf.HttpResponse(200, {}, json.dumps({"collections": listing}))
        if "/collections/" in url:
            name = url.split("/collections/")[1].split("/")[0]
            page = int(url.rsplit("page=", 1)[1])
            ids = list(cols[name])[(page - 1) * PAGE : page * PAGE]
            return rf.HttpResponse(200, {}, json.dumps({"products": [product(n) for n in ids]}))
        n = int(url.rsplit("/products/h", 1)[1][: -len(".js")])
        return rf.HttpResponse(200, {}, json.dumps(js_product(n)))

    meta = {
        "crawl": "sitemap",
        "next_page": 1,
        "handles": {f"h{i}": [str(i), UPDATED, LASTMOD] for i in range(1, 101)},
    }
    net = Net(handler)
    # 2 sitemap + 1 discovery + 6 + 6 (cA, cB: 5 full pages and the empty one that ends them)
    # + 1 (cC) collection pages + 27 products = 43
    row = df.fetch_store(fetcher(net), REC, meta, requests=80, raw_dir=None)
    assert not any("/collections/cD/" in u for u in net.urls)  # stopped: sitemap path takes over
    assert row["coll_stalled"] and row["new"] == 30
    assert net.count("/products/") == 27 and row["requests"] == 1 + 43  # incl. robots
    assert row["status"] == rf.OK and row["meta"]["crawl"] == "complete"
    assert len(row["meta"]["handles"]) == total and row["items"] == 3 + 27


def test_a_store_left_in_collection_mode_reads_its_sitemap_and_stays_unfinished() -> None:
    """Run D: libas sat in collection mode and never re-read its sitemap (www alias fixed since)."""
    handles = {f"h{i}": [str(i), UPDATED, ""] for i in range(1, 31)}
    meta = {
        "crawl": "collections",
        "via": "collections",
        "next_page": 1,
        "handles": handles,
        "coll": {"names": ["a"], "disc_done": True, "idx": 0, "page": 1, "yields": [0, 0, 0]},
    }
    sm = {f"h{i}": LASTMOD for i in range(1, 36)}  # 5 handles unknown to the state
    net = Net(delta_handler(sm))
    row = df.fetch_store(fetcher(net), REC, meta, requests=1 + 2 + 3, raw_dir=None)
    # the 30 it read without a sitemap were never added to the index: all 35 are new
    assert row["mode"] == "delta" and row["sitemap_product_count"] == 35 and row["new"] == 35
    assert net.count("/collections/") == 0  # stalled pass (0, 0, 0): straight to the sitemap path
    assert row["remaining"] == 32 and row["meta"]["crawl"] == "sitemap"  # not authoritative yet


def test_a_sitemap_that_is_itself_a_product_urlset_is_read() -> None:
    """Run D: virgio's sitemap.xml is a <urlset> of 4,980 urls, no index."""
    meta = {"crawl": "complete", "next_page": 1, "handles": {"h1": ["1", UPDATED, LASTMOD]}}

    def handler(url: str) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return ROBOTS
        if url.endswith("/sitemap.xml"):
            return rf.HttpResponse(200, {}, product_sitemap({"h1": LASTMOD, "h2": LASTMOD}))
        return rf.HttpResponse(200, {}, json.dumps({"product": product(2)}))

    row = df.fetch_store(fetcher(Net(handler)), REC, meta, requests=80, raw_dir=None)
    assert row["status"] == rf.OK and row["sitemap_product_count"] == 2 and row["new"] == 1


def test_workflow_input_requests_per_store_defaults_to_60_and_slow_stores_are_paced() -> None:
    text = (
        Path(__file__).resolve().parents[1]
        / ".github"
        / "workflows"
        / "catalogue-refresh.yml"
    )
    body = text.read_text(encoding="utf-8")
    assert "requests_per_store:" in body and 'default: "60"' in body
    assert "pages_per_store" not in body and "products_per_store" not in body
    assert df.DEFAULT_REQUESTS_PER_STORE == 60 and df.DEFAULT_MIN_GAP_S == 2.0
    assert df.MIN_GAP_S == 1.0  # the etiquette floor does not move
    slow = {
        "mohanlalsons",
        "5-elements",
        "chappers",
        "fashor",
        "houseofvian",
        "jadeblue",
        "kalpraag",
        "kraftojodhpur",
        "powerlook",
        "silvertraq",
        "sukkhi",
        "thejewelbox",
        "vhaan",
    }
    assert set(df.DEFAULT_STORE_OVERRIDES) == slow | {"libas"} and len(slow) == 13
    assert {df.DEFAULT_STORE_OVERRIDES[s] for s in slow} == {(3.0, 40)}
    for slug in slow:  # the workflow input default carries the same 13 entries
        assert f"{slug}=3.0:40" in body
    assert df.parse_store_overrides(f"{s}=3.0:40" for s in slow)  # and they all parse
    # libas alone may exceed the run budget (architect 2026-12-18): 70 at 2.0 s, and the
    # workflow default carries it too
    assert df.RAISED_BUDGET_STORES == {"libas": 70}
    assert df.DEFAULT_STORE_OVERRIDES["libas"] == (2.0, 70) and "libas=2.0:70" in body
