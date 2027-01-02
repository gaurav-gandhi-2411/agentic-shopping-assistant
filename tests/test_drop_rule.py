"""The corroborated drop rule (docs/ops/first-gated-rollout.md, section 5.4): the pure rule, then the
builder applying it. Hermetic: no network, fake embedder, fixed clock."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_incremental_build import FakeEmbedder, prod, store_rep  # noqa: E402
from test_incremental_sitemap_drop import CH_OK, _handles, _prepare, _prev  # noqa: E402

from src.refresh import dead_links as dead
from src.refresh import drop_rule as rule
from src.refresh import incremental as inc
from src.refresh.sitemap_alert import render_alert_issue

NOW = datetime(2026, 12, 30, 6, 0, tzinfo=timezone.utc)


# --- the three triggers (section 5.2): strict comparisons -----------------------------------------


@pytest.mark.parametrize(
    ("held", "listed", "previous", "candidates", "want"),
    [
        (100, 80, None, 20, []),  # exactly 0.8 x and exactly 20% do not trigger
        (100, 79, None, 0, ["listed_below_held"]),
        (100, 200, 250, 0, []),
        (100, 199, 250, 0, ["listed_below_previous"]),
        (100, 100, None, 21, ["many_candidates"]),
        (100, 10, 100, 95, ["listed_below_held", "listed_below_previous", "many_candidates"]),
        (0, 50, None, 0, []),
    ],
)
def test_triggers(held: int, listed: int, previous: int | None, candidates: int, want: list) -> None:
    assert rule.triggers(held, listed, previous, candidates) == want


@pytest.mark.parametrize(
    ("n", "need"), [(500, 36), (40, 36), (39, 36), (21, 19), (10, 9), (9, 9), (1, 1)]
)
def test_dead_needed_is_36_of_40_or_90_percent_rounded_up(n: int, need: int) -> None:
    assert rule.dead_needed(n) == need


# --- the sample's verdict ---------------------------------------------------------------------------


def _sample(
    statuses: list[tuple[str, int]], pool: int | None = None, at: datetime = NOW
) -> dict[str, Any]:
    """A drawn sample: one ``(status, tries)`` per link, ids 1..n, out of ``pool`` candidates."""
    return {
        "candidates": [str(i) for i in range(1, (pool or len(statuses)) + 1)],
        "links": [
            {
                "article_id": str(i),
                "handle": f"h{i}",
                "status": s,
                "tries": t,
                "at": at.isoformat() if t else "",
            }
            for i, (s, t) in enumerate(statuses, 1)
        ],
    }


DEAD_LINK, LIVE_LINK, OPEN = ("404", 1), ("200", 1), ("", 0)


def _verdict(statuses: list[tuple[str, int]], pool: int = 100, now: datetime = NOW) -> str:
    s = _sample(statuses, pool)
    return rule.verdict(s, set(s["candidates"]), now)


def test_36_dead_of_40_pass_and_35_fail() -> None:
    assert _verdict([DEAD_LINK] * 36 + [LIVE_LINK] * 4) == rule.PASSED
    assert _verdict([DEAD_LINK] * 35 + [LIVE_LINK] * 5) == rule.FAILED


def test_an_unfinished_sample_never_passes_even_with_36_dead() -> None:
    assert _verdict([DEAD_LINK] * 36 + [OPEN] * 4) == rule.OPEN


def test_a_sample_that_can_no_longer_pass_has_failed() -> None:
    assert _verdict([LIVE_LINK] * 5 + [OPEN] * 35) == rule.FAILED
    assert _verdict([LIVE_LINK] * 4 + [OPEN] * 36) == rule.OPEN


def test_fewer_than_40_candidates_need_90_percent() -> None:
    assert _verdict([DEAD_LINK] * 19 + [LIVE_LINK] * 2, pool=21) == rule.PASSED
    assert _verdict([DEAD_LINK] * 18 + [LIVE_LINK] * 3, pool=21) == rule.FAILED


@pytest.mark.parametrize("status", ["network_error", "429", "500", "redirect_refused"])
def test_an_unverifiable_link_gets_one_retry_then_counts_as_not_dead(status: str) -> None:
    assert _verdict([DEAD_LINK] * 36 + [LIVE_LINK] * 3 + [(status, 1)]) == rule.OPEN
    assert _verdict([DEAD_LINK] * 36 + [LIVE_LINK] * 3 + [(status, 2)]) == rule.PASSED
    assert _verdict([DEAD_LINK] * 35 + [LIVE_LINK] * 4 + [(status, 2)]) == rule.FAILED


def test_a_redirect_to_a_page_that_is_not_a_product_is_dead_evidence() -> None:
    assert _verdict([("redirect_to_non_product:collection", 1)] * 40) == rule.PASSED


def test_evidence_is_valid_for_seven_days_from_its_oldest_link() -> None:
    s = _sample([DEAD_LINK] * 40, 100)
    s["links"][7]["at"] = (NOW - timedelta(days=7)).isoformat()
    pool = set(s["candidates"])
    assert rule.verdict(s, pool, NOW) == rule.PASSED  # exactly seven days still counts
    assert rule.verdict(s, pool, NOW + timedelta(seconds=1)) == rule.EXPIRED


def test_a_sampled_row_that_is_no_candidate_any_more_counts_as_not_dead() -> None:
    s = _sample([DEAD_LINK] * 37 + [LIVE_LINK] * 3, 100)
    pool = set(s["candidates"])
    assert rule.verdict(s, pool - {"1"}, NOW) == rule.PASSED
    assert rule.verdict(s, pool - {"1", "2"}, NOW) == rule.FAILED


def test_no_sample_is_no_evidence() -> None:
    assert rule.verdict(None, {"1"}, NOW) == rule.NONE


# --- the frozen previous count (section 5.3, point 3) -------------------------------------------------


def test_the_previous_count_is_frozen_while_the_fall_is_not_corroborated() -> None:
    assert rule.next_previous(1000, 700, executed=False) == 1000
    assert rule.next_previous(1000, 700, executed=True) == 700
    assert rule.next_previous(1000, 800, executed=False) == 800  # recovered to 0.8 x: it moves
    assert rule.next_previous(None, 700, executed=False) == 700


# --- one definition of dead ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "want"),
    [
        ("404", dead.DEAD),
        ("410", dead.DEAD),
        ("redirect_to_non_product:homepage", dead.DEAD),
        ("200", dead.LIVE),
        ("403", dead.UNVERIFIABLE),
        ("503", dead.UNVERIFIABLE),
        ("429", dead.UNVERIFIABLE),
        ("network_error", dead.UNVERIFIABLE),
        ("redirect_refused", dead.UNVERIFIABLE),
        ("robots_disallow", dead.UNVERIFIABLE),
        ("budget_used", dead.UNVERIFIABLE),
    ],
)
def test_outcome_of_a_status(status: str, want: str) -> None:
    assert dead.outcome(status) == want


@pytest.mark.parametrize(
    ("path", "kind"),
    [
        ("/products/red-kurta", "product"),
        ("/products/red-kurta/", "product"),
        ("/en-in/products/red-kurta", "product"),
        ("/collections/sale/products/red-kurta", "product"),
        ("/PRODUCTS/x", "product"),
        ("/products/%E2%84%A2-x?variant=1", "product"),
        ("/", "homepage"),
        ("/en", "homepage"),
        ("/collections/sale", "collection"),
        ("/collections", "collection"),
        ("/search", "search"),
        ("/products", "other"),
        ("/products//", "other"),
        ("/products/a/b", "other"),
        ("/pages/sold-out", "other"),
    ],
)
def test_product_path_kind(path: str, kind: str) -> None:
    assert dead.product_path_kind(path) == kind


# --- the builder --------------------------------------------------------------------------------------


def _item(i: int, handle: str, price: str = "100") -> dict[str, Any]:
    return {**prod(i, price=price), "handle": handle}


def _prepare_with_handle(slug: str, products: list[dict]) -> list[dict]:
    rows = _prepare(slug, products)
    for r, p in zip(rows, products, strict=True):
        r["pdp_handle"] = p.get("handle") or r["pdp_handle"]
    return rows


def _feed(
    listed: set[str] | None,
    products: list[dict] | None = None,
    evidence: dict[str, Any] | None = None,
    **kw: Any,
) -> inc.FeedStore:
    return inc.FeedStore(
        "s",
        inc.PARTIAL,
        products or [],
        incremental=True,
        sitemap_handles=None if listed is None else frozenset(listed),
        sitemap_complete=kw.pop("complete", listed is not None),
        sitemap_children=kw.pop("children", CH_OK),
        evidence=evidence,
        **kw,
    )


def _build(feed: inc.FeedStore, held: int = 100, executes_drops: bool = False) -> inc.BuildResult:
    return inc.build_incremental(
        [feed],
        _prev("s", range(1, held + 1)),
        _prepare_with_handle,
        FakeEmbedder(),
        now=NOW,
        executes_drops=executes_drops,
    )


def _ids(res: inc.BuildResult) -> set[int]:
    return {int(r.article_id) for r in res.state.rows}


def _evidence(gone: range, dead_n: int = 40, **kw: Any) -> dict[str, Any]:
    """Evidence whose 40 links are the first of ``gone``: ``dead_n`` dead, the rest live."""
    s = _sample([DEAD_LINK] * dead_n + [LIVE_LINK] * (40 - dead_n))
    s["candidates"] = [str(i) for i in gone]
    for link, i in zip(s["links"], gone, strict=False):
        link["article_id"] = str(i)
    # Section 5.7: a block drop also needs the store's feed read to its end in the last 7 days.
    now = datetime.now(timezone.utc).isoformat()
    feed = {"next_page": 2, "started": now, "done": now, "seen": {}}
    return {"previous_listed": None, "sample": s, "feed": feed, **kw}


def test_an_untriggered_store_drops_on_absence_alone() -> None:
    res = _build(_feed(_handles(*range(1, 81))))
    r = store_rep(res, "s")
    assert (r["triggers"], r["sitemap_note"], r["sitemap_dropped"]) == ([], "applied", 20)
    assert _ids(res) == set(range(1, 81)) and res.report["sitemap_alerts"] == []


def test_a_triggered_store_carries_everything_until_its_sample_passes() -> None:
    listed = _handles(*range(1, 51))
    r = store_rep(res := _build(_feed(listed)), "s")
    assert r["triggers"] == ["listed_below_held", "many_candidates"]
    assert (r["sitemap_note"], r["corroboration"]) == ("not_corroborated", rule.NONE)
    assert r["sitemap_dropped"] == 0 and len(_ids(res)) == 100
    (alert,) = res.report["sitemap_alerts"]
    assert alert["reason"] == "not_corroborated" and alert["corroboration"] == rule.NONE

    res = _build(_feed(listed, evidence=_evidence(range(51, 101), 36)))
    r = store_rep(res, "s")
    assert (r["sitemap_note"], r["corroboration"], r["sitemap_dropped"]) == (
        "applied",
        rule.PASSED,
        50,
    )
    assert _ids(res) == set(range(1, 51)) and res.report["sitemap_alerts"] == []


def test_a_failed_sample_carries_and_alerts() -> None:
    res = _build(_feed(_handles(*range(1, 51)), evidence=_evidence(range(51, 101), 35)))
    assert store_rep(res, "s")["corroboration"] == rule.FAILED
    assert len(_ids(res)) == 100 and len(res.report["sitemap_alerts"]) == 1


def test_only_rows_that_were_candidates_when_the_sample_was_drawn_may_drop() -> None:
    ev = _evidence(range(51, 96))  # rows 96..100 left the sitemap after the draw
    res = _build(_feed(_handles(*range(1, 51)), evidence=ev))
    r = store_rep(res, "s")
    assert (r["sitemap_dropped"], r["candidates_carried"]) == (45, 5)
    assert _ids(res) == {*range(1, 51), *range(96, 101)}


def test_a_triggered_store_needs_a_sitemap_read_in_the_run_that_drops() -> None:
    ev = _evidence(range(51, 101))
    res = _build(_feed(_handles(*range(1, 51)), evidence=ev, listing_reused=True))
    r = store_rep(res, "s")
    assert (r["sitemap_dropped"], r["corroboration"]) == (0, rule.LISTING_REUSED)
    # an untriggered store may drop from the listing it read earlier the same day
    res = _build(_feed(_handles(*range(1, 91)), listing_reused=True))
    assert store_rep(res, "s")["sitemap_dropped"] == 10


def test_a_fall_against_the_last_count_triggers_and_the_count_stays_frozen() -> None:
    listed = _handles(*range(1, 91)) | {f"n{i}" for i in range(10)}
    ev = {"previous_listed": 200, "sample": None}
    res = _build(_feed(listed, evidence=ev))
    r = store_rep(res, "s")
    assert r["triggers"] == ["listed_below_previous"] and r["sitemap_dropped"] == 0
    assert res.evidence["s"]["previous_listed"] == 200


def test_only_an_executed_drop_moves_the_frozen_count() -> None:
    listed = _handles(*range(1, 51))
    ev = _evidence(range(51, 101), previous_listed=200)
    assert _build(_feed(listed, evidence=ev)).evidence["s"]["previous_listed"] == 200
    done = _build(_feed(listed, evidence=ev), executes_drops=True)
    assert done.evidence["s"]["previous_listed"] == 50


def test_evidence_is_discarded_when_no_trigger_holds_and_kept_when_nothing_was_read() -> None:
    ev = _evidence(range(51, 101), previous_listed=100)
    res = _build(_feed(_handles(*range(1, 101)), evidence=ev))
    assert res.evidence["s"] == {"previous_listed": 100, "sample": None}
    res = _build(_feed(frozenset(), evidence=ev, complete=False))
    assert res.evidence["s"] == ev


def test_a_held_row_that_only_the_feed_shows_is_a_candidate() -> None:
    listed = _handles(*range(1, 91))
    res = _build(_feed(listed, [_item(95, "h95")]))  # untriggered: dropped although just fetched
    r = store_rep(res, "s")
    assert 95 not in _ids(res) and r["sitemap_dropped"] == 10 and r["changed"] == 0
    res = _build(_feed(_handles(*range(1, 51)), [_item(95, "h95", price="777")]))
    row = next(x for x in res.state.rows if x.article_id == "95")  # triggered: carried, updated
    assert row.content_hash != "hash"


def test_a_product_the_sitemap_does_not_list_is_never_added() -> None:
    listed = _handles(*range(1, 101)) | {"listed-new"}
    res = _build(_feed(listed, [_item(500, "listed-new"), _item(501, "feed-only")]))
    r = store_rep(res, "s")
    assert (r["new"], r["feed_only_skipped"]) == (1, 1)
    assert 500 in _ids(res) and 501 not in _ids(res)


@pytest.mark.parametrize("listed", [None, frozenset()])
def test_an_unusable_sitemap_adds_nothing_updates_the_held_rows_and_alerts(
    listed: frozenset[str] | None,
) -> None:
    sold_out = _item(3, "h3")
    sold_out["variants"][0]["available"] = False
    items = [_item(1, "h1", price="777"), _item(500, "brand-new"), sold_out]
    res = _build(_feed(listed, items, complete=False))
    r = store_rep(res, "s")
    assert (r["new"], r["changed"], r["sitemap_dropped"], r["feed_only_skipped"]) == (0, 1, 0, 1)
    assert _ids(res) == set(range(1, 101)) - {3}  # sold out is an update, not a drop
    assert len(res.report["sitemap_alerts"]) == 1


def test_a_renamed_product_is_updated_not_dropped() -> None:
    listed = _handles(*range(1, 100)) | {"h100-new"}
    res = _build(_feed(listed, [_item(100, "h100-new")]))
    r = store_rep(res, "s")
    assert (r["sitemap_absent_refetched"], r["sitemap_dropped"]) == (1, 0)
    row = next(x for x in res.state.rows if x.article_id == "100")
    assert row.row["pdp_handle"] == "h100-new"


def test_a_rename_with_the_same_content_still_updates_the_link() -> None:
    prev = _prev("s", range(1, 101))
    item = _item(100, "h100-new")
    prev.rows[-1].content_hash = inc.content_hash(inc.item_view(item))
    listed = _handles(*range(1, 100)) | {"h100-new"}
    res = inc.build_incremental(
        [_feed(listed, [item])], prev, _prepare_with_handle, FakeEmbedder(), now=NOW
    )
    row = next(x for x in res.state.rows if x.article_id == "100")
    assert row.row["pdp_handle"] == "h100-new"


def test_a_rename_to_a_handle_the_sitemap_does_not_list_is_still_a_candidate() -> None:
    res = _build(_feed(_handles(*range(1, 100)), [_item(100, "elsewhere")]))
    assert store_rep(res, "s")["sitemap_dropped"] == 1 and 100 not in _ids(res)


def test_the_base_rows_always_add_up() -> None:
    """The identity ``drop_reconcile`` checks: base = drops + other drops + carried + refetched."""
    gone_item, kept_item = _item(95, "h95"), _item(5, "h5", price="9")
    for listed, ev in [
        (_handles(*range(1, 91)), None),
        (_handles(*range(1, 51)), None),
        (_handles(*range(1, 51)), _evidence(range(51, 101))),
    ]:
        r = store_rep(_build(_feed(listed, [gone_item, kept_item], evidence=ev)), "s")
        assert r["state_rows"] == r["dropped"] + r["retained"] + r["unchanged"] + r["changed"]


def test_every_store_whose_sitemap_was_not_read_alerts() -> None:
    for status in ("rate_limited", "sitemap_empty", "network_error", "robots_unreachable"):
        feed = inc.FeedStore("s", status)
        res = _build(feed)
        assert len(_ids(res)) == 100, status
        assert [a["slug"] for a in res.report["sitemap_alerts"]] == ["s"], status


def test_a_store_the_shrink_guard_holds_back_raises_an_alert() -> None:
    """Rehearsal data, globalrepublic: 2,443 of 3,740 rows sold out. Most new products were feed-only, so
    the store fell under the guard and would have stayed unrefreshed with nobody told."""
    sold_out = [prod(i, avail=False) for i in range(1, 32)]
    feed = inc.FeedStore(
        "s", inc.OK, sold_out, incremental=True, sitemap_complete=True, sitemap_children=CH_OK,
        sitemap_handles=_handles(*range(1, 41)),
    )  # fmt: skip
    res = inc.build_incremental([feed], _prev("s", range(1, 41)), _prepare, FakeEmbedder())
    r = store_rep(res, "s")
    assert (r["carry_reason"], r["kept"], r["sitemap_note"]) == ("shrink_guard", 40, "applied")
    (alert,) = res.report["sitemap_alerts"]
    assert (alert["slug"], alert["reason"]) == ("s", "shrink_guard")
    assert "shrink_guard" in res.report["warnings"][0]
    assert "half" in render_alert_issue([alert])[1]
