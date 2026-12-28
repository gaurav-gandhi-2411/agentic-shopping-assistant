"""Backlog rule: a store is refreshed in page mode, whatever the lastmod says, when the bulk
``/products.json`` pages that cover its sitemap are at most 80% of its per-handle queue
(new + changed): ceil(listed / 250) <= 0.8 x backlog (virgio: ~846 changed handles vs 14 pages).
Hermetic: fake HTTP and clock, no network."""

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
    fetcher,
    js_product,
    product_sitemap,
    sitemap_index,
)
from test_delta_fetch_pages import feed_product  # noqa: E402

OLD = "2026-11-01T00:00:00+00:00"
PAGE = 250  # the production page size; the boundary tests rely on exact multiples of it


def site(total: int, *, collections: bool = False):
    """A store listing ``total`` handles, all at lastmod OLD; feed pages of PAGE products."""

    def handler(url: str) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return ROBOTS
        if url.endswith("/sitemap.xml"):
            return rf.HttpResponse(200, {}, sitemap_index("sitemap_products_1.xml"))
        if "sitemap_products_1.xml" in url:
            sm = product_sitemap({f"h{i}": OLD for i in range(1, total + 1)})
            return rf.HttpResponse(200, {}, sm)
        if "/collections.json" in url:
            return rf.HttpResponse(200, {}, json.dumps({"collections": []}))
        if "/products.json" in url:
            page = int(url.rsplit("page=", 1)[1])
            ids = range((page - 1) * PAGE + 1, min(page * PAGE, total) + 1)
            return rf.HttpResponse(
                200, {}, json.dumps({"products": [feed_product(n) for n in ids]})
            )
        handle = url.rsplit("/products/", 1)[1][: -len(".js")]
        return rf.HttpResponse(200, {}, json.dumps(js_product(int(handle[1:]))))

    return handler


def meta_known(known: int, **extra) -> dict:
    """The first ``known`` handles are in the state with the current lastmod (so unchanged)."""
    return {
        "crawl": "complete",
        "next_page": 1,
        "handles": {f"h{i}": [str(i), OLD, OLD] for i in range(1, known + 1)},
        **extra,
    }


def run_store(total: int, new: int, **kw):
    net = Net(site(total))
    row = df.fetch_store(fetcher(net), REC, meta_known(total - new), 80, None, **kw)
    return row, net


def test_backlog_above_the_pages_needed_switches_to_page_mode_with_reason_and_numbers() -> None:
    row, net = run_store(100, 3)  # 100 listed = 1 page; 1 <= 0.8 x 3
    assert row["page_mode_reason"] == "backlog"
    assert (row["backlog"], row["pages_needed"], row["est_requests_saved"]) == (3, 1, 2)
    assert "lastmod_unusable" not in row  # the lastmod was fine: only the backlog fired
    assert net.count("/products/") == 0 and net.count("/products.json") == 1  # one short page
    assert (row["status"], row["items"], row["page_mode"]) == (rf.OK, 100, "complete")


@pytest.mark.parametrize(
    ("listed", "new", "page_mode"),
    [
        # page mode iff pages <= 0.8 x backlog, i.e. 5 x pages <= 4 x backlog
        (100, 1, False),  # 1 page vs backlog 1: 1 > 0.8
        (100, 2, True),  # 1 <= 1.6
        (600, 2, False),  # 3 pages vs 2
        (500, 2, False),  # exactly two full pages: 2 > 1.6
        (500, 3, True),  # 2 <= 2.4 (3 requests: the empty page too, so it saves 0)
        (501, 3, False),  # one past the multiple needs a third page: 3 > 2.4
        (501, 4, True),  # 3 <= 3.2
        (250, 1, False),  # one full page
        (250, 2, True),
        (251, 2, False),  # 251 -> 2 pages: 2 > 1.6
        (251, 3, True),
        (1000, 4, False),  # 4 pages: 4 > 3.2
        (1000, 5, True),  # exact boundary: 4 <= 4.0
    ],
)
def test_boundary_at_exact_multiples_of_the_page_size(
    listed: int, new: int, page_mode: bool
) -> None:
    row, net = run_store(listed, new)
    if page_mode:
        assert row["pages_needed"] == -(-listed // PAGE)
        # a pass ends on a short page: an exact multiple costs one extra, empty, request
        requests = listed // PAGE + 1
        assert net.count("/products.json") == requests == row["est_page_requests"]
        assert row["est_requests_saved"] == new - requests
    assert (row.get("page_mode_reason") == "backlog") is page_mode
    assert (net.count("/products.json") > 0) is page_mode
    assert (net.count("/products/") == 0) is page_mode


def test_a_lastmod_unusable_store_reports_that_reason_even_when_the_backlog_also_fires() -> None:
    net = Net(site(100))
    stale = meta_known(100)
    stale["handles"] = {
        h: [v[0], v[1], "2026-10-01T00:00:00+00:00"] for h, v in stale["handles"].items()
    }
    row = df.fetch_store(fetcher(net), REC, stale, 80, None)  # all 100 moved: 100% > 50%
    assert row["page_mode_reason"] == "lastmod_unusable" and row["lastmod_unusable"] is True
    assert (row["backlog"], row["pages_needed"], row["est_requests_saved"]) == (100, 1, 99)
    assert row["est_page_requests"] == 1


def test_a_store_in_collections_first_mode_is_not_switched_and_says_why() -> None:
    net = Net(site(100))
    meta = meta_known(97, crawl="sitemap")  # an unfinished sitemap crawl: collections_first
    row = df.fetch_store(fetcher(net), REC, meta, 80, None)
    assert "page_mode_reason" not in row and net.count("/products.json") == 0
    assert row["backlog_rule_skipped"] == "collections_first" and row["backlog"] == 3
    assert net.count("/products/") == 3


def test_a_store_above_the_page_cap_is_not_switched_and_says_why(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(df, "PAGE_CAP_ITEMS", 50)  # 100 listed > 50
    row, net = run_store(100, 3)
    assert "page_mode_reason" not in row and net.count("/products.json") == 0
    assert "PAGE_CAP_ITEMS" in row["backlog_rule_skipped"]
    assert net.count("/products/") == 3


def test_no_backlog_rule_fields_when_the_rule_does_not_apply_at_all() -> None:
    row, _ = run_store(100, 0)
    assert not {"page_mode_reason", "backlog", "est_requests_saved", "backlog_rule_skipped"} & set(
        row
    )


def test_backlog_pass_that_runs_out_of_budget_resumes_like_a_lastmod_pass() -> None:
    net1 = Net(site(1000))  # 4 pages
    r1 = df.fetch_store(fetcher(net1), REC, meta_known(990), 5, None)  # robots + 2 sitemap + 2 pages
    assert r1["page_mode_reason"] == "backlog" and r1["status"] == df.PARTIAL
    assert r1["meta"]["page_mode"] is True and r1["meta"]["page_next"] == 3
    assert net1.count("/products/") == 0

    net2 = Net(site(1000))
    r2 = df.fetch_store(fetcher(net2), REC, r1["meta"], 80, None)
    pages = [u.rsplit("page=", 1)[1] for u in net2.urls if "/products.json" in u]
    assert pages == ["3", "4", "5"] and net2.count("/products/") == 0  # resumed, no per-handle
    assert r2["page_mode_reason"] == "resuming" and "est_requests_saved" not in r2
    assert (r2["status"], r2["page_mode"]) == (rf.OK, "complete")
    assert "page_mode" not in r2["meta"] and "page_next" not in r2["meta"]


def test_run_summary_and_markdown_report_requests_saved_per_store_and_in_total(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [0.0]
    monkeypatch.setattr(
        rf, "GLOBAL_THROTTLE", rf.DomainThrottle(clock=lambda: clock[0], sleep=lambda s: None)
    )
    out = df.run(
        [REC.slug],
        {REC.slug: meta_known(90)},  # 100 listed, 10 new: 10 - 1 page
        None,
        http_get=Net(site(100)),
        min_gap_s=1.0,
        sleep=lambda s: None,
    )
    row = out["stores"][0]
    assert (row["backlog"], row["pages_needed"], row["est_requests_saved"]) == (10, 1, 9)
    assert out["est_requests_saved_by_reason"] == {"backlog": 9}
    assert out["est_requests_saved_total"] == sum(out["est_requests_saved_by_reason"].values()) == 9
    md = df.to_markdown(out)
    assert "| backlog | 10 | 1 | 1 | 9 |" in md
    assert "requests saved by page mode, by reason (backlog - est. page requests): backlog=9" in md
    header, sep = md.splitlines()[:2]
    assert header.count("|") == sep.count("|")


def test_exact_multiple_costs_one_more_request_than_pages_needed_and_saves_nothing() -> None:
    row, net = run_store(500, 3)  # 500 listed = 2 pages by the trigger, 3 requests in practice
    assert (row["backlog"], row["pages_needed"], row["est_page_requests"]) == (3, 2, 3)
    assert row["page_mode_reason"] == "backlog" and row["est_requests_saved"] == 0
    assert net.count("/products.json") == 3 and net.count("/products/") == 0
    short, net2 = run_store(499, 3)  # not a multiple: 2 pages, the second one short
    assert (short["pages_needed"], short["est_page_requests"], short["est_requests_saved"]) == (
        2,
        2,
        1,
    )
    assert net2.count("/products.json") == 2


def test_hysteresis_9000_listed_with_a_backlog_of_37_stays_per_handle() -> None:
    row, net = run_store(9000, 37)  # 36 pages > 0.8 x 37 = 29.6: not clearly cheaper
    assert "page_mode_reason" not in row and "backlog_rule_skipped" not in row
    assert net.count("/products.json") == 0 and net.count("/products/") == 37


def test_a_backlog_above_the_per_handle_cap_goes_to_page_mode() -> None:
    # 2,500 listed = 10 pages; 100 handles would need 3 runs at 40 a run; 10 <= 80
    row, net = run_store(2500, 100, product_requests=40)
    assert row["page_mode_reason"] == "backlog" and net.count("/products/") == 0
    assert (row["pages_needed"], row["est_page_requests"]) == (10, 11)
    assert net.count("/products.json") == 11 and row["est_requests_saved"] == 100 - 11
    assert (row["status"], row["items"]) == (rf.OK, 2500)


def test_virgio_like_store_pages_the_whole_catalogue_in_14_requests() -> None:
    row, net = run_store(3419, 846)  # virgio: ceil(3,419 / 250) = 14 pages vs 846 handles
    assert row["page_mode_reason"] == "backlog"
    assert (row["backlog"], row["pages_needed"], row["est_page_requests"]) == (846, 14, 14)
    assert net.count("/products.json") == 14 and net.count("/products/") == 0
    assert row["est_requests_saved"] == 846 - 14 and row["status"] == rf.OK


def test_an_empty_sitemap_and_no_known_handles_never_pages() -> None:
    # backlog 0 and pages 0: "0 <= 0.8 x 0" must not count as a win (it never fired before the ratio)
    net = Net(site(0))
    row = df.fetch_store(fetcher(net), REC, meta_known(0), 80, None)
    assert not {"page_mode_reason", "backlog", "backlog_rule_skipped"} & set(row)
    assert net.count("/products.json") == 0 and net.count("/products/") == 0
    assert row["status"] == rf.OK and row["items"] == 0
