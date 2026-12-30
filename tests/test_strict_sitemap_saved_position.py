"""A store WITH a saved position applies the same sitemap completeness checks as one without
(architect and GG decision, 2026-12-27). Hermetic: fake HTTP; the builder runs for real."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
sys.path.insert(0, str(Path(__file__).parent))
import delta_fetch as df  # noqa: E402
import refresh_feed as rf  # noqa: E402
from incremental_build import load_feeds  # noqa: E402
from test_delta_fetch import (  # noqa: E402
    REC,
    Net,
    _Emb,
    _prepare,
    fetcher,
    product,
    product_sitemap,
    sitemap_index,
)
from test_delta_fetch_sitemap_first import LM, _handler, _served  # noqa: E402

from src.refresh import delta  # noqa: E402
from src.refresh import incremental as inc  # noqa: E402

N = 40
IDS = range(1, N + 1)
TWO = sitemap_index("sitemap_products_1.xml", "sitemap_products_2.xml")
EVEN = product_sitemap({f"h{n}": LM for n in range(2, N + 1, 2)})
# Every case still lists at least 80% of the rows, so only the completeness check protects the rest.
LISTED = list(range(1, 201))


def _ok(body: str) -> rf.HttpResponse:
    return rf.HttpResponse(200, {}, body)


BAD: dict[str, dict[str, rf.HttpResponse]] = {
    "index empty": {"/sitemap.xml": _ok("")},
    "index html": {"/sitemap.xml": _ok("<html>down</html>")},
    "index cut off": {"/sitemap.xml": _ok(TWO[:-15])},
    "child on another host": {
        "/sitemap.xml": _ok(
            TWO.replace(
                "</sitemapindex>",
                "<sitemap><loc>https://cdn.example/sitemap_products_3.xml</loc></sitemap></sitemapindex>",
            )
        )
    },
    "capital P on another host": {
        "/sitemap.xml": _ok(
            TWO.replace(
                "</sitemapindex>",
                "<sitemap><loc>https://cdn.example/sitemap_Products_3.xml</loc></sitemap></sitemapindex>",
            )
        )
    },
    "no sitemap (404)": {"/sitemap.xml": rf.HttpResponse(404, {}, "Not Found")},
    "child not https": {"/sitemap.xml": _ok(TWO.replace("https://", "http://", 1))},
    "child empty": {"sitemap_products_2.xml": _ok("")},
    "child html": {"sitemap_products_2.xml": _ok("<html>down</html>")},
    "child cut off": {"sitemap_products_2.xml": _ok(EVEN[:-9])},
    "child is an index": {"sitemap_products_2.xml": _ok(TWO)},
}
POSITIONS = {
    "complete": {"crawl": "complete", "next_page": 1},
    "sitemap driven": {"crawl": "sitemap", "next_page": 1},
    "collections": {"crawl": "collections", "next_page": 1},
}


def _meta(position: str) -> dict[str, Any]:
    return {**POSITIONS[position], "handles": {f"h{n}": [str(n), LM, LM] for n in IDS}}


def _build(row: dict, raw: Path) -> tuple[dict, dict]:
    res = inc.build_incremental(load_feeds({"stores": [row]}, raw), _served(N), _prepare, _Emb())
    return res.report["stores"][0], res.report


@pytest.mark.parametrize("case", BAD)
@pytest.mark.parametrize("position", POSITIONS)
def test_an_unusable_sitemap_changes_nothing_and_alerts(
    tmp_path: Path, position: str, case: str
) -> None:
    net = Net(_handler(LISTED, [], children=2, answers=BAD[case]))
    row = df.fetch_store(fetcher(net), REC, _meta(position), 60, tmp_path)
    rep, report = _build(row, tmp_path)
    assert row["status"] == df.SITEMAP_INVALID and row["meta"] is None  # the saved position stays
    assert not row.get("sitemap_complete") and not list(tmp_path.glob("*__sitemap.json.gz"))
    assert (
        net.count("/products") == 0 and net.count("/collections") == 0
    )  # no product or page request
    assert rep["dropped"] == 0 and rep["sitemap_dropped"] == 0 and rep["carried_over"] == N
    assert rep["sitemap_note"] == "sitemap_not_complete"
    assert [(a["slug"], a["reason"]) for a in report["sitemap_alerts"]] == [
        (REC.slug, "sitemap_not_complete")
    ]


def test_a_cut_off_child_used_to_drop_rows_and_no_longer_does(tmp_path: Path) -> None:
    """36 of 40 rows listed (90%), the rest hidden behind a cut-off file."""
    kids = {
        "sitemap_products_1.xml": _ok(product_sitemap({f"h{n}": LM for n in range(1, 37)})),
        "sitemap_products_2.xml": _ok(product_sitemap({f"h{n}": LM for n in IDS})[:120]),
    }
    net = Net(_handler([], [], children=2, answers=kids))
    row = df.fetch_store(fetcher(net), REC, _meta("complete"), 60, tmp_path)
    rep, _ = _build(row, tmp_path)
    assert rep["sitemap_dropped"] == 0 and rep["carried_over"] == N


def test_a_whole_sitemap_still_drops_an_absent_row(tmp_path: Path) -> None:
    net = Net(_handler(list(range(1, N)), [], children=2))
    row = df.fetch_store(fetcher(net), REC, _meta("complete"), 60, tmp_path)
    rep, report = _build(row, tmp_path)
    assert row["status"] == rf.OK and row["sitemap_complete"] is True
    assert rep["sitemap_note"] == "applied" and rep["sitemap_dropped"] == 1
    assert not report["sitemap_alerts"]


def test_the_evidence_of_a_refused_sitemap_is_kept() -> None:
    net = Net(_handler(LISTED, [], children=2, answers=BAD["child cut off"]))
    row = df.fetch_store(fetcher(net), REC, _meta("complete"), 60, None)
    kids = row["sitemap_children"]
    assert [k["parsed"] for k in kids] == [True, False] and kids[1]["status"] == 200
    assert "cut off" in row["detail"]


def test_a_page_capped_crawl_that_meets_a_cut_off_sitemap_keeps_its_pages_and_alerts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The crawl hits the page cap and turns to the sitemap in the same run."""
    monkeypatch.setattr(rf, "FEED_PAGE_SIZE", 10)
    monkeypatch.setattr(df, "PAGE_CAP_ITEMS", 20)

    answers = {
        "page=1": _ok(json.dumps({"products": [product(n) for n in range(1, 11)]})),
        "page=2": _ok(json.dumps({"products": [product(n) for n in range(11, 21)]})),
        "page=3": rf.HttpResponse(400, {}, "Page * Limit exceeds the 25000 limit."),
        **BAD["child cut off"],
    }
    net = Net(_handler(LISTED, [], children=2, answers=answers))
    row = df.fetch_store(fetcher(net), REC, None, 60, tmp_path)
    rep, report = _build(row, tmp_path)
    assert row["status"] == df.PARTIAL and row["items"] == 20
    assert rep["sitemap_dropped"] == 0
    assert [a["reason"] for a in report["sitemap_alerts"]] == ["sitemap_not_complete"]


@pytest.mark.parametrize("position", POSITIONS)
@pytest.mark.parametrize("failure", ["429", "network"])
def test_a_child_that_stops_the_run_alerts_and_keeps_everything(
    tmp_path: Path, failure: str, position: str
) -> None:
    """The store stays ``partial`` with its position; without the alert nobody would know."""
    inner = _handler(LISTED, [], children=2)

    def handler(url: str) -> rf.HttpResponse:
        if "sitemap_products_2.xml" in url:
            if failure == "network":
                raise rf.NetworkError("timed out")
            return rf.HttpResponse(429, {}, "")
        return inner(url)

    row = df.fetch_store(fetcher(Net(handler)), REC, _meta(position), 60, tmp_path)
    rep, report = _build(row, tmp_path)
    assert row["status"] == df.PARTIAL and row["meta"] == _meta(position)
    assert rep["dropped"] == 0 and rep["retained"] == N
    assert [a["reason"] for a in report["sitemap_alerts"]] == ["sitemap_not_complete"]


@pytest.mark.parametrize("position", POSITIONS)
@pytest.mark.parametrize("budget", [2, 3])  # robots.txt, the index, child 1
def test_our_own_budget_ending_inside_the_sitemap_keeps_everything_and_alerts(
    tmp_path: Path, budget: int, position: str
) -> None:
    net = Net(_handler(LISTED, [], children=2))
    row = df.fetch_store(fetcher(net), REC, _meta(position), budget, tmp_path)
    rep, report = _build(row, tmp_path)
    assert row["status"] == df.PARTIAL and rep["dropped"] == 0
    # rollout doc 5.4, point 5: a sitemap that is unusable in a run is an alert, whatever the reason
    assert [a["reason"] for a in report["sitemap_alerts"]] == ["sitemap_child_failed"]


def test_a_product_child_with_a_capital_p_is_followed() -> None:
    answers = {
        "/sitemap.xml": _ok(sitemap_index("sitemap_Products_1.xml")),
        "sitemap_Products_1.xml": _ok(product_sitemap({f"h{n}": LM for n in IDS})),
    }
    net = Net(_handler([], [], answers=answers))
    row = df.fetch_store(fetcher(net), REC, _meta("complete"), 60, None)
    assert row["sitemap_complete"] is True and net.count("sitemap_Products_1.xml") == 1


def _stops(part: str, failure: str):  # noqa: ANN202
    """The two-child store, but the URL holding ``part`` answers ``failure``."""
    inner = _handler(LISTED, [], children=2)

    def handler(url: str) -> rf.HttpResponse:
        if part in url:
            if failure == "network":
                raise rf.NetworkError("timed out")
            return rf.HttpResponse(int(failure), {}, "oops")
        return inner(url)

    return handler


@pytest.mark.parametrize(
    ("failure", "status", "reason"),
    [
        ("429", df.PARTIAL, "no_sitemap"),
        ("network", df.PARTIAL, "no_sitemap"),
        ("500", rf.HTTP_ERROR, "store_stopped"),
        ("401", rf.HTTP_ERROR, "store_stopped"),
    ],
)
def test_a_failing_index_keeps_everything_and_alerts(
    tmp_path: Path, failure: str, status: str, reason: str
) -> None:
    net = Net(_stops("/sitemap.xml", failure))
    row = df.fetch_store(fetcher(net), REC, _meta("complete"), 60, tmp_path)
    rep, report = _build(row, tmp_path)
    assert row["status"] == status and rep["dropped"] == 0
    assert "sitemap_error" not in row
    assert [a["reason"] for a in report["sitemap_alerts"]] == [reason]


def test_a_child_404_keeps_its_own_status_and_alerts_once(tmp_path: Path) -> None:
    net = Net(_stops("sitemap_products_2.xml", "404"))
    row = df.fetch_store(fetcher(net), REC, _meta("complete"), 60, tmp_path)
    rep, report = _build(row, tmp_path)
    assert row["status"] == rf.NOT_SHOPIFY and rep["carried_over"] == N
    assert [a["reason"] for a in report["sitemap_alerts"]] == ["sitemap_child_failed"]


@pytest.mark.parametrize(
    ("part", "failure", "budget", "status", "items", "alerts"),
    [
        # nothing to read: the pages are still fetched, the sitemap adds and drops nothing
        ("/sitemap.xml", "404", 60, df.PARTIAL, 20, 1),
        ("sitemap_products_2.xml", "404", 60, df.PARTIAL, 20, 1),
        # a store without a finished crawl is skipped in this run (rollout doc 5.6, point 2; 429: 5.4)
        ("sitemap_products_2.xml", "500", 60, rf.HTTP_ERROR, 0, 1),
        ("sitemap_products_2.xml", "429", 60, rf.RATE_LIMITED, 0, 1),
        ("/sitemap.xml", "500", 60, rf.HTTP_ERROR, 0, 1),
        # robots.txt, the whole sitemap (3), two pages: our budget, no failing sitemap
        ("no such url", "500", 6, df.PARTIAL, 20, 0),
        # robots.txt, the index, child 1: our budget ends inside the sitemap, so it is unusable
        ("no such url", "500", 3, df.PARTIAL, 0, 1),
    ],
    ids=[
        "index 404",
        "child 404",
        "child 500",
        "child 429",
        "index 500",
        "budget",
        "budget inside the sitemap",
    ],
)
def test_a_page_capped_crawl_reports_a_failing_sitemap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    part: str,
    failure: str,
    budget: int,
    status: str,
    items: int,
    alerts: int,
) -> None:
    monkeypatch.setattr(rf, "FEED_PAGE_SIZE", 10)
    monkeypatch.setattr(df, "PAGE_CAP_ITEMS", 20)
    stops = _stops(part, failure)
    pages = {
        "page=1": _ok(json.dumps({"products": [product(n) for n in range(1, 11)]})),
        "page=2": _ok(json.dumps({"products": [product(n) for n in range(11, 21)]})),
        "page=3": rf.HttpResponse(400, {}, "Page * Limit exceeds the 25000 limit."),
    }

    def handler(url: str) -> rf.HttpResponse:
        return next((r for p, r in pages.items() if url.endswith(p)), None) or stops(url)

    net = Net(handler)
    row = df.fetch_store(fetcher(net), REC, None, budget, tmp_path)
    rep, report = _build(row, tmp_path)
    assert (row["status"], row["items"]) == (status, items) and rep["sitemap_dropped"] == 0
    assert items or net.count("/products.json") == 0
    assert len(report["sitemap_alerts"]) == alerts


@pytest.mark.parametrize("name", ["sitemap_blogs_1.xml", "sitemap_pages_1.xml"])
def test_a_foreign_file_that_lists_no_products_is_ignored(tmp_path: Path, name: str) -> None:
    extra = f"<sitemap><loc>https://cdn.example/{name}</loc></sitemap></sitemapindex>"
    index = {"/sitemap.xml": _ok(TWO.replace("</sitemapindex>", extra))}
    net = Net(_handler(LISTED, [], children=2, answers=index))
    row = df.fetch_store(fetcher(net), REC, _meta("complete"), 60, tmp_path)
    assert row["sitemap_complete"] is True and row["status"] != df.SITEMAP_INVALID


@pytest.mark.parametrize("path", ["/sitemap_products_1.xml", "/Sitemap_PRODUCTS_1.xml"])
def test_product_paths_in_any_letter_case(path: str) -> None:
    assert delta.is_product_path(path) and not delta.is_product_path("/sitemap_pages_1.xml")
