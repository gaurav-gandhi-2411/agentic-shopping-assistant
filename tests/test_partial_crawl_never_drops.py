"""Architect decision 1: a partial crawl never proves absence.

Products not seen in an incomplete page/sitemap crawl are CARRIED, never dropped. The only
absence-based drop is ``plan_sitemap_drop`` with a complete sitemap (flag AND every child 200 and
parsed). ``known_ids`` (handles from earlier or partial runs) never drops a row by itself.
Observation-based removals (the product WAS fetched and is sold out / unpriced) stay allowed.

Hermetic: fake embedder, in-memory state only.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
sys.path.insert(0, str(Path(__file__).parent))
import delta_fetch as df  # noqa: E402
import incremental_build as ib  # noqa: E402
from test_incremental_build import prod, store_rep  # noqa: E402
from test_incremental_sitemap_drop import CH_OK, _build, _handles, _kids, _prev  # noqa: E402

from src.refresh import incremental as inc  # noqa: E402

BASE = range(1, 51)  # 50 served rows, handles h1..h50
FETCHED = [prod(n) for n in range(1, 4)]  # ids 1-3 fetched this run
KNOWN = {str(n) for n in range(1, 31)}  # a handle map that lags: covers 30 of the 50 base rows
META = {"crawl": "complete", "next_page": 1, "handles": {}}


def _feed(
    status: str = inc.PARTIAL,
    handles: set[str] | None = None,
    *,
    complete: bool = False,
    children: list[dict] | None = None,
    known_ids: set[str] | None = KNOWN,
    authoritative: bool = False,
    incremental: bool = True,
    products: list[dict] | None = None,
) -> inc.FeedStore:
    return inc.FeedStore(
        "s",
        status,
        FETCHED if products is None else products,
        incremental=incremental,
        known_ids=known_ids,
        meta=META,
        sitemap_handles=None if handles is None else frozenset(handles),
        sitemap_complete=complete,
        sitemap_children=children,
        known_authoritative=authoritative,
    )


def _kept(res) -> set[str]:
    return {r.article_id for r in res.state.rows}


ALL = {str(n) for n in BASE}


@pytest.mark.parametrize(
    "feed",
    [
        # partial page-mode pass, sitemap read incomplete (no handles at all)
        _feed(handles=None),
        # sitemap read stopped by the request budget: no sitemap, meta crawl complete, known_ids
        # present, no per-child evidence (the suspected gap: note no_sitemap + known_ids)
        _feed(handles=None, children=None),
        # budget stop AFTER some children were read: evidence shows a child never requested
        _feed(handles=None, children=_kids(200, None)),
        # a child sitemap not 200 although the flag claims complete
        _feed(handles=_handles(*range(1, 46)), complete=True, children=_kids(200, 503)),
        # a child answered 200 but did not parse
        _feed(
            handles=_handles(*range(1, 46)),
            complete=True,
            children=[{**_kids(200)[0], "parsed": False}],
        ),
        # complete flag True but the children evidence is missing
        _feed(handles=_handles(*range(1, 46)), complete=True, children=None),
        # children fine but the complete flag is False
        _feed(handles=_handles(*range(1, 46)), complete=False, children=CH_OK),
        # complete page-mode pass but NO usable sitemap: known_ids alone must not drop
        _feed(handles=None, authoritative=True, status=inc.OK),
        # known_authoritative with a refused sitemap (child failed)
        _feed(
            handles=_handles(*range(1, 46)),
            complete=True,
            children=_kids(200, 503),
            authoritative=True,
            status=inc.OK,
        ),
        # collections crawl partial: known_ids is None, cursor not finished
        _feed(known_ids=None, handles=None),
        # first crawl ok, no sitemap at all, ids known: still never an absence drop
        _feed(status=inc.OK, handles=None),
    ],
    ids=[
        "page_pass_partial_incomplete_sitemap",
        "budget_stop_no_children_evidence",
        "budget_stop_child_never_requested",
        "child_not_200",
        "child_not_parsed",
        "complete_flag_without_children_evidence",
        "children_ok_flag_false",
        "known_authoritative_no_sitemap",
        "known_authoritative_child_failed",
        "collections_partial",
        "crawl_complete_no_sitemap_known_ids",
    ],
)
def test_incomplete_evidence_carries_every_unfetched_base_row(feed: inc.FeedStore) -> None:
    res = _build(feed, _prev("s", BASE))
    r = store_rep(res, "s")
    assert _kept(res) == ALL, f"dropped: {sorted(ALL - _kept(res), key=int)}"
    assert r["sitemap_dropped"] == 0 and r["dropped"] == 0
    assert r["retained"] + r["fetched"] >= len(ALL)  # unfetched rows retained, fetched re-built


def test_legacy_partial_crawl_without_incremental_flag_carries_the_store() -> None:
    """A non-incremental PARTIAL feed saw only part of the store: it must not drop the rest."""
    products = [prod(n) for n in range(1, 31)]  # 30 of the 50 seen: 20 absent, none proven gone
    feed = _feed(incremental=False, known_ids=None, handles=None, products=products)
    res = _build(feed, _prev("s", BASE))
    assert _kept(res) == ALL
    assert store_rep(res, "s")["carry_reason"] != ""


def test_complete_sitemap_with_all_children_ok_drops_absent_rows_only() -> None:
    """Positive control: complete flag AND children 200+parsed drops exactly the absent handles,
    even when ``known_ids`` (30 of 50) would have dropped more."""
    feed = _feed(handles=_handles(*range(1, 46)), complete=True, children=CH_OK)
    res = _build(feed, _prev("s", BASE))
    r = store_rep(res, "s")
    assert r["sitemap_note"] == "applied" and r["sitemap_dropped"] == 5
    assert _kept(res) == {str(n) for n in range(1, 46)}


def test_complete_sitemap_plus_complete_page_pass_still_drops_only_via_the_sitemap() -> None:
    feed = _feed(
        handles=_handles(*range(1, 46)), complete=True, children=CH_OK, authoritative=True
    )
    res = _build(feed, _prev("s", BASE))
    assert _kept(res) == {str(n) for n in range(1, 46)}
    assert store_rep(res, "s")["sitemap_dropped"] == 5


def test_known_ids_would_drop_is_reported_but_not_applied() -> None:
    res = _build(_feed(handles=None), _prev("s", BASE))
    r = store_rep(res, "s")
    # ids 31..50 are not in KNOWN and not fetched: the old rule would have dropped them
    assert r["known_ids_would_drop"] == 20
    assert res.report["totals"]["known_ids_would_drop"] == 20
    assert r["dropped"] == 0


def test_fetched_sold_out_product_is_still_dropped_observation_based() -> None:
    sold_out = [prod(5, avail=False)]
    res = _build(_feed(handles=None, known_ids=None, products=sold_out), _prev("s", BASE))
    assert _kept(res) == ALL - {"5"}
    assert store_rep(res, "s")["dropped"] == 1


def test_non_incremental_ok_feed_carries_absent_rows_and_reports_what_it_would_drop() -> None:
    """A legacy whole-feed read has no sitemap, so absence proves nothing (strict rule)."""
    products = [prod(n) for n in range(1, 41)]  # 40 of 50 seen; 41..50 absent
    feed = _feed(
        status=inc.OK, incremental=False, known_ids=None, handles=None, products=products
    )
    res = _build(feed, _prev("s", BASE))
    r = store_rep(res, "s")
    assert _kept(res) == ALL
    assert (r["dropped"], r["retained"], r["feed_absent_would_drop"]) == (0, 10, 10)
    assert res.report["totals"]["feed_absent_would_drop"] == 10


def test_non_incremental_ok_feed_still_drops_a_fetched_sold_out_item() -> None:
    products = [prod(n) for n in range(1, 41)]
    products[4] = prod(5, avail=False)
    feed = _feed(
        status=inc.OK, incremental=False, known_ids=None, handles=None, products=products
    )
    res = _build(feed, _prev("s", BASE))
    assert _kept(res) == ALL - {"5"} and store_rep(res, "s")["dropped"] == 1


def test_shrink_guard_carry_zeroes_every_claimed_drop_or_retention() -> None:
    sold_out = [prod(n, avail=False) for n in range(1, 31)]  # 30 of 50 observed gone
    feed = _feed(
        status=inc.OK, handles=_handles(*range(1, 51)), complete=True, children=CH_OK,
        known_ids=set(), authoritative=True, products=sold_out,
    )
    res = _build(feed, _prev("s", BASE))
    r = store_rep(res, "s")
    assert r["carry_reason"] == "shrink_guard" and _kept(res) == ALL
    for k in ("known_ids_would_drop", "feed_absent_would_drop", "retained", "sitemap_dropped"):
        assert r[k] == 0, k
    assert res.report["totals"]["known_ids_would_drop"] == 0


# --- end to end: delta_fetch-shaped summary -> load_feeds -> build_incremental -----------------
def _write_raw(raw: Path, sitemap: set[str] | None, pages: list[dict]) -> None:
    if sitemap is not None:
        f = raw / df.SITEMAP_FILE.format(slug="s")
        f.write_bytes(gzip.compress(json.dumps({"handles": sorted(sitemap)}).encode()))
    if pages:
        (raw / "s__p0001.json.gz").write_bytes(
            gzip.compress(json.dumps({"products": pages}).encode())
        )


def _summary(status: str, meta: dict, **extra: object) -> dict:
    return {"stores": [{"slug": "s", "status": status, "meta": meta, **extra}]}


def _e2e(summary: dict, raw: Path):
    (feed,) = ib.load_feeds(summary, raw)
    return _build(feed, _prev("s", BASE))


def test_e2e_budget_stopped_sitemap_read_carries_every_unfetched_row(tmp_path: Path) -> None:
    # previous meta (crawl complete, lagging handle map of 30 ids), no flag, no handles file
    meta = {"crawl": "complete", "next_page": 1, "handles": {f"h{n}": [str(n), "", ""] for n in range(1, 31)}}
    _write_raw(tmp_path, None, [])
    res = _e2e(_summary("partial", meta, sitemap_children=_kids(200, None)), tmp_path)
    r = store_rep(res, "s")
    assert _kept(res) == ALL and r["dropped"] == 0 and r["sitemap_dropped"] == 0
    assert r["known_ids_would_drop"] == 20


def _page_pass_summary(children: list[dict]) -> dict:
    meta = {
        "crawl": "complete", "next_page": 1, "page_mode": True, "page_next": 3,
        "handles": {f"h{n}": [str(n), "", ""] for n in range(1, 31)},
    }
    return _summary("partial", meta, sitemap_complete=True, page_mode="partial",
                    sitemap_children=children)


def test_e2e_partial_page_pass_drops_only_rows_absent_from_a_complete_sitemap(
    tmp_path: Path,
) -> None:
    _write_raw(tmp_path, _handles(*range(1, 46)), [prod(n) for n in range(1, 4)])
    res = _e2e(_page_pass_summary(CH_OK), tmp_path)
    r = store_rep(res, "s")
    assert r["sitemap_note"] == "applied" and r["sitemap_dropped"] == 5
    assert _kept(res) == {str(n) for n in range(1, 46)}


def test_e2e_same_page_pass_with_a_non_200_child_drops_nothing(tmp_path: Path) -> None:
    _write_raw(tmp_path, _handles(*range(1, 46)), [prod(n) for n in range(1, 4)])
    res = _e2e(_page_pass_summary(_kids(200, 503)), tmp_path)
    r = store_rep(res, "s")
    assert r["sitemap_note"] == "sitemap_child_failed" and r["sitemap_dropped"] == 0
    assert _kept(res) == ALL
