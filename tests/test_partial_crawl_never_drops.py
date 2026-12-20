"""Architect decision 1: a partial crawl never proves absence.

Products not seen in an incomplete page/sitemap crawl are CARRIED, never dropped. The only
absence-based drop is ``plan_sitemap_drop`` with a complete sitemap (flag AND every child 200 and
parsed). ``known_ids`` (handles from earlier or partial runs) never drops a row by itself.
Observation-based removals (the product WAS fetched and is sold out / unpriced) stay allowed.

Hermetic: fake embedder, in-memory state only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_incremental_build import FakeEmbedder, prod, store_rep  # noqa: E402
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


def test_fake_embedder_is_importable() -> None:
    assert FakeEmbedder().text_calls == []
