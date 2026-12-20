"""Rollout rule for PARTIAL stores: drop served rows whose handle left the store's full sitemap.

Hermetic: fake embedder, fake HTTP, tmp_path only. Covers the builder rule (fail-closed cases,
per-store log, a mohanlalsons-like case, complete-store behaviour unchanged), the fetch side that
writes the handle set, and the per-store pacing override.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
sys.path.insert(0, str(Path(__file__).parent))
import delta_fetch as df  # noqa: E402
import incremental_build as ib  # noqa: E402
import refresh_feed as rf  # noqa: E402
from test_delta_fetch import REC, Net, delta_handler, fetcher  # noqa: E402
from test_incremental_build import FakeEmbedder, prod, store_rep  # noqa: E402

from src.refresh import incremental as inc  # noqa: E402
from src.refresh import state as st  # noqa: E402


def _prepare(slug: str, products: list[dict]) -> list[dict]:
    return [
        {
            "article_id": str(p["id"]),
            "prod_name": p["title"],
            "gender": "women",
            "search_text": p["title"],
            "pdp_handle": f"h{p['id']}",
            "store": slug,
        }
        for p in products
    ]


def _row(slug: str, n: int, handle: str | None = "auto") -> st.StateRow:
    row = {"article_id": str(n), "prod_name": f"P{n}", "store": slug}
    if handle is not None:
        row["pdp_handle"] = f"h{n}" if handle == "auto" else handle
    return st.StateRow(
        slug,
        str(n),
        "hash",
        row,
        np.zeros(st.TEXT_DIM, np.float32),
        np.zeros(st.CLIP_DIM, np.float32),
    )


def _prev(slug: str, ids: range, **kw: str | None) -> st.IndexState:
    return st.IndexState([_row(slug, n, **kw) for n in ids], {slug: "ok"}, "t", {})


def _build(feed: inc.FeedStore, prev: st.IndexState):
    return inc.build_incremental([feed], prev, _prepare, FakeEmbedder())


def _kids(*statuses: int | None) -> list[dict]:
    """Fetch evidence of product child sitemaps: HTTP status per child (None = never requested)."""
    return [
        {
            "path": f"/sitemap_products_{i}.xml",
            "verdict": "ok",
            "status": st_,
            "parsed": st_ == 200,
            "handles": 0,
        }
        for i, st_ in enumerate(statuses, 1)
    ]


CH_OK = _kids(200, 200)  # every child 200 and parsed


def _partial(
    handles: set[str] | None,
    complete: bool = True,
    products: list[dict] | None = None,
    children: list[dict] | None = CH_OK,
) -> inc.FeedStore:
    products = products or []
    return inc.FeedStore(
        "s",
        inc.PARTIAL,
        products,
        incremental=True,
        sitemap_handles=None if handles is None else frozenset(handles),
        sitemap_complete=complete,
        sitemap_children=children,
    )


def _handles(*ns: int) -> set[str]:
    return {f"h{n}" for n in ns}


def test_partial_store_drops_absent_handles_keeps_the_rest_and_logs_per_store() -> None:
    prev = _prev("s", range(1, 101))  # 100 served rows
    res = _build(_partial(_handles(*range(1, 81))), prev)  # 20 handles left the sitemap
    r = store_rep(res, "s")
    assert (r["state_rows"], r["sitemap_dropped"], r["retained"], r["kept"]) == (100, 20, 80, 80)
    assert r["dropped"] == 20 and r["carried_over"] == 0 and r["fetched"] == 0
    kept = {x.article_id for x in res.state.rows}
    assert kept == {str(n) for n in range(1, 81)}
    assert res.report["totals"]["sitemap_dropped"] == 20
    assert res.report["warnings"] == []


def test_mohanlalsons_like_complete_plausible_sitemap_drops_the_absent_rows() -> None:
    """Served 1,733, sitemap 2,257 handles (349 of the served ones among them), every child 200:
    listed/previous = 1.30 >= 0.8, so the 1,384 absent rows drop. The verified drop of 80% of the
    base must not be undone by the shrink guard (which would carry all 1,733 rows over)."""
    prev = _prev("s", range(1, 1734))
    listed = _handles(*range(1, 350)) | {f"new{i}" for i in range(2257 - 349)}
    res = _build(_partial(listed), prev)
    r = store_rep(res, "s")
    assert len(listed) == 2257
    assert (r["state_rows"], r["base_matched"], r["base_absent"]) == (1733, 349, 1384)
    assert (r["sitemap_dropped"], r["kept"], r["sitemap_note"]) == (1384, 349, "applied")
    assert r["carry_reason"] == "" and r["sitemap_listed"] == 2257 and r["previous_known"] == 1733
    assert res.report["warnings"] == [] and res.report["sitemap_alerts"] == []


def test_count_collapse_below_80_percent_of_previous_known_keeps_rows_and_alerts() -> None:
    """300 handles listed against 1,733 previous known (ratio 0.173): refuse, keep every row."""
    prev = _prev("s", range(1, 1734))
    res = _build(_partial(_handles(*range(1, 301))), prev)
    r = store_rep(res, "s")
    assert (r["sitemap_dropped"], r["kept"], r["sitemap_note"]) == (0, 1733, "listed_below_floor")
    (alert,) = res.report["sitemap_alerts"]
    assert (alert["slug"], alert["reason"], alert["listed"], alert["previous_known"]) == (
        "s",
        "listed_below_floor",
        300,
        1733,
    )
    assert alert["ratio"] == round(300 / 1733, 4) and alert["floor_percent"] == 80
    assert alert["children"] == CH_OK and "REFUSED" in res.report["warnings"][0]


@pytest.mark.parametrize(("listed", "applies"), [(80, True), (79, False), (81, True)])
def test_the_floor_is_exactly_0_8_of_previous_known(listed: int, applies: bool) -> None:
    """previous 100: 80 listed is exactly 0.8 and applies; 79 refuses. Integer arithmetic."""
    res = _build(_partial(_handles(*range(1, listed + 1))), _prev("s", range(1, 101)))
    r = store_rep(res, "s")
    assert (r["sitemap_note"] == "applied") is applies
    assert r["kept"] == (listed if applies else 100)
    assert bool(res.report["sitemap_alerts"]) is not applies


@pytest.mark.parametrize(
    "children",
    [_kids(200, 503), _kids(200, None), _kids(200, 404), None, []],
    ids=["child_5xx", "child_not_requested", "child_404", "no_evidence", "empty_evidence"],
)
def test_truncated_child_sitemap_means_no_drop_rows_kept_alert_numbers_present(children) -> None:
    """A plausible count (2,257 vs 1,733) is not enough: one child not 200, not requested, or no
    evidence at all is an incomplete read, and an incomplete read drops nothing."""
    prev = _prev("s", range(1, 1734))
    listed = _handles(*range(1, 350)) | {f"new{i}" for i in range(2257 - 349)}
    res = _build(_partial(listed, children=children), prev)
    r = store_rep(res, "s")
    assert (r["sitemap_dropped"], r["kept"], r["sitemap_note"]) == (0, 1733, "sitemap_child_failed")
    (alert,) = res.report["sitemap_alerts"]
    assert (alert["listed"], alert["previous_known"], alert["ratio"]) == (2257, 1733, 1.3024)
    assert alert["children"] == (children or [])


def test_a_stopped_store_with_a_failing_child_is_carried_and_alerted() -> None:
    feed = inc.FeedStore("s", "http_error", sitemap_children=_kids(200, 503))
    res = _build(feed, _prev("s", range(1, 51)))
    r = store_rep(res, "s")
    assert (r["carried_over"], r["sitemap_note"]) == (50, "sitemap_child_failed")
    (alert,) = res.report["sitemap_alerts"]
    assert (alert["previous_known"], alert["children"][1]["status"]) == (50, 503)


def test_first_run_previous_known_is_the_seeded_served_count() -> None:
    """Rows carrying the served-seed hash: previous known = the seeded served count, labelled."""
    rows = [_row("s", n) for n in range(1, 101)]
    for r_ in rows:
        r_.content_hash = st.SEED_CONTENT_HASH
    res = _build(
        _partial(_handles(*range(1, 51))), st.IndexState(rows, {"s": "ok"}, "served-seed", {})
    )
    r = store_rep(res, "s")
    assert (r["previous_known"], r["previous_known_source"], r["sitemap_note"]) == (
        100,
        "seeded_served",
        "listed_below_floor",
    )
    assert res.report["sitemap_alerts"][0]["previous_known_source"] == "seeded_served"
    plain = _build(_partial(_handles(*range(1, 51))), _prev("s", range(1, 101)))
    assert store_rep(plain, "s")["previous_known_source"] == "state"


def test_large_drop_ratio_constant_and_note_are_gone() -> None:
    assert not hasattr(inc, "SITEMAP_DROP_LARGE_RATIO")
    assert inc.SITEMAP_LISTED_FLOOR_PERCENT == 80


def test_fetched_this_run_are_added_and_never_dropped() -> None:
    prev = _prev("s", range(1, 51))
    feed = _partial(_handles(*range(1, 41), 900), products=[prod(900)])
    res = _build(feed, prev)
    r = store_rep(res, "s")
    assert (r["fetched"], r["new"], r["sitemap_dropped"], r["kept"]) == (1, 1, 10, 41)
    assert "900" in {x.article_id for x in res.state.rows}


@pytest.mark.parametrize(
    ("handles", "complete", "note"),
    [
        (None, True, "no_sitemap"),  # sitemap never read this run
        (_handles(*range(1, 41)), False, "sitemap_not_complete"),  # read not affirmed complete
        (set(), True, "sitemap_empty"),  # e.g. virgio sitemap_empty
        # 45 listed >= 0.8 x 50 but none is a stored handle: a key mismatch never wipes a store
        ({f"zzz{i}" for i in range(45)}, True, "no_handle_overlap"),
    ],
)
def test_fail_closed_keeps_every_served_row(handles, complete, note) -> None:
    prev = _prev("s", range(1, 51))
    res = _build(_partial(handles, complete), prev)
    r = store_rep(res, "s")
    assert (r["sitemap_dropped"], r["kept"], r["sitemap_note"]) == (0, 50, note)
    assert (len(res.report["warnings"]) == 0) == (note == "no_sitemap")  # others are loud


def test_rows_without_a_handle_cannot_be_checked_and_are_kept() -> None:
    state = st.IndexState(
        [_row("s", n) for n in range(1, 31)] + [_row("s", n, handle=None) for n in range(31, 41)],
        {"s": "ok"},
        "t",
        {},
    )
    res = _build(_partial(_handles(*range(1, 11)) | {f"x{i}" for i in range(22)}), state)
    r = store_rep(res, "s")
    assert (r["sitemap_dropped"], r["kept"]) == (
        20,
        20,
    )  # 20 absent dropped; 10 listed + 10 unknown kept


def _ok(handles: set[str] | None, products: list[dict] | None = None, **kw) -> inc.FeedStore:
    return inc.FeedStore(
        "s",
        inc.OK,
        products or [],
        incremental=True,
        sitemap_handles=None if handles is None else frozenset(handles),
        sitemap_complete=handles is not None,
        sitemap_children=CH_OK,
        **kw,
    )


def test_ok_store_gets_the_rule_too_with_base_fields_and_an_applied_note() -> None:
    """Seeded base of 50 served rows, sitemap lists 40 of them: an OK store drops the other 10."""
    res = _build(_ok(_handles(*range(1, 41))), _prev("s", range(1, 51)))
    r = store_rep(res, "s")
    assert (r["state_rows"], r["base_rows"], r["base_matched"], r["base_absent"]) == (
        50,
        50,
        40,
        10,
    )
    assert (r["sitemap_dropped"], r["kept"], r["sitemap_note"]) == (10, 40, "applied")
    assert res.report["warnings"] == []


def test_every_store_has_a_sitemap_note_and_non_incremental_ok_is_no_sitemap() -> None:
    legacy = inc.FeedStore("s", inc.OK, [prod(1)])  # fetch_pass feed: no incremental, no sitemap
    carried = inc.FeedStore("c", "http_error")
    res = inc.build_incremental(
        [legacy, carried], _prev("s", range(1, 4)), _prepare, FakeEmbedder()
    )
    assert store_rep(res, "s")["sitemap_note"] == "no_sitemap"
    assert store_rep(res, "c")["sitemap_note"] == "not_evaluated"


def test_stale_known_ids_do_not_drop_base_rows_the_sitemap_still_lists() -> None:
    """mohanlalsons: the handle map lagged the sitemap (440 vs 2,257). With the sitemap rule applied,
    ``known_ids`` must not drop a served row whose handle is listed."""
    base = _prev("s", range(1, 51))
    feed = _ok(_handles(*range(1, 51)), known_ids={"1", "2"})  # known ids cover 2 of 50 rows
    r = store_rep(_build(feed, base), "s")
    assert (r["sitemap_dropped"], r["kept"], r["carry_reason"]) == (0, 50, "")
    # without a usable sitemap, known ids still never drop (partial crawls prove no absence)
    r2 = store_rep(_build(_ok(None, known_ids={str(n) for n in range(1, 46)}), base), "s")
    assert r2["kept"] == 50 and r2["sitemap_note"] == "no_sitemap"
    assert r2["known_ids_would_drop"] == 5
    # a complete page-mode pass does not make known ids authoritative either (2026-12-20)
    feed3 = _ok(
        _handles(*range(1, 51)), known_ids={str(n) for n in range(1, 41)}, known_authoritative=True
    )
    assert store_rep(_build(feed3, base), "s")["kept"] == 50


def test_run_f_shape_fetched_items_without_availability_are_carried_not_dropped() -> None:
    """Run F: fetched items had no availability signal (``/products/<h>.json``). They are excluded
    from candidates, but their base rows must be carried, and never trip the shrink guard."""

    def no_signal(n: int) -> dict:
        p = prod(n)
        p["variants"] = [{"price": "999"}]  # no ``available`` key at all
        return p

    base = _prev("s", range(1, 101))
    feed = _ok(_handles(*range(1, 101)), [no_signal(n) for n in range(1, 101)])
    res = _build(feed, base)
    r = store_rep(res, "s")
    assert r["fetched"] == 100 and r["availability_unknown"] == 100
    assert (r["kept"], r["retained"], r["dropped"], r["carry_reason"]) == (100, 100, 0, "")
    assert r["new"] == r["changed"] == 0 and res.report["carried_over_stores"] == {}


def test_sold_out_fetched_items_are_still_dropped() -> None:
    """Availability KNOWN and false is a real removal: only unknown is carried."""
    sold = prod(1, avail=False)
    r = store_rep(_build(_ok(_handles(*range(1, 51)), [sold]), _prev("s", range(1, 51))), "s")
    assert r["kept"] == 49 and r["dropped"] == 1


def test_stopped_store_is_carried_over_untouched() -> None:
    prev = _prev("s", range(1, 51))
    feed = inc.FeedStore("s", "sitemap_empty", sitemap_handles=frozenset(), sitemap_complete=False)
    r = store_rep(_build(feed, prev), "s")
    assert (r["carried_over"], r["sitemap_dropped"], r["carry_reason"]) == (50, 0, "sitemap_empty")


# --- fetch side + loader ------------------------------------------------------------------------


def _meta(n: int) -> dict:
    return {
        "crawl": "complete",
        "next_page": 1,
        "handles": {
            f"h{i}": [str(i), "2026-10-01T00:00:00+00:00", "2026-11-01T00:00:00+00:00"]
            for i in range(1, n + 1)
        },
    }


def test_fetch_store_writes_full_sitemap_handles_and_flags_complete(tmp_path: Path) -> None:
    sm = {f"h{i}": "2026-11-01T00:00:00+00:00" for i in range(1, 31)}
    row = df.fetch_store(fetcher(Net(delta_handler(sm))), REC, _meta(30), 80, tmp_path)
    assert row["sitemap_complete"] is True and "_sitemap_handles" not in row
    got = json.loads(
        gzip.decompress((tmp_path / df.SITEMAP_FILE.format(slug=REC.slug)).read_bytes())
    )
    assert got["handles"] == sorted(sm)


def test_loader_needs_the_flag_and_a_readable_non_empty_file(tmp_path: Path) -> None:
    assert ib.load_sitemap_handles(tmp_path, "s") is None  # missing file
    f = tmp_path / df.SITEMAP_FILE.format(slug="s")
    f.write_bytes(gzip.compress(json.dumps({"handles": []}).encode()))
    assert ib.load_sitemap_handles(tmp_path, "s") is None  # empty
    f.write_bytes(b"not gzip")
    assert ib.load_sitemap_handles(tmp_path, "s") is None  # corrupt
    f.write_bytes(gzip.compress(json.dumps({"handles": ["a", "b"]}).encode()))
    assert ib.load_sitemap_handles(tmp_path, "s") == frozenset({"a", "b"})
    summary = {"stores": [{"slug": "s", "status": "partial", "meta": _meta(1)}]}  # no flag
    assert ib.load_feeds(summary, tmp_path)[0].sitemap_handles is None
    summary["stores"][0]["sitemap_complete"] = True
    feed = ib.load_feeds(summary, tmp_path)[0]
    assert feed.sitemap_complete and feed.sitemap_handles == frozenset({"a", "b"})


# --- per-store pacing ---------------------------------------------------------------------------


def test_store_override_parsing_and_validation() -> None:
    assert df.parse_store_overrides(["mohanlalsons=3.0:40"]) == {"mohanlalsons": (3.0, 40)}
    for bad in (
        "mohanlalsons",
        "mohanlalsons=0.5:40",
        "mohanlalsons=3:0",
        "nope=3:4",
        "mohanlalsons=x:4",
    ):
        with pytest.raises(ValueError):
            df.parse_store_overrides([bad])


@pytest.mark.usefixtures("per_handle_only")
def test_store_override_widens_the_gap_and_lowers_the_budget(monkeypatch) -> None:
    sm = {f"h{i}": "2026-11-01T00:00:00+00:00" for i in range(1, 31)}
    sm.update({f"h{i}": "2026-11-01T00:00:00+00:00" for i in range(100, 160)})  # 60 new
    net = Net(delta_handler(sm))
    sleeps: list[float] = []
    clock = [0.0]

    def sleep(s: float) -> None:
        sleeps.append(s)
        clock[0] += s

    # run() builds its fetcher on the shared throttle: swap in one with a fake clock (no real sleep)
    monkeypatch.setattr(
        rf, "GLOBAL_THROTTLE", rf.DomainThrottle(clock=lambda: clock[0], sleep=sleep)
    )
    out = df.run(
        [REC.slug],
        {REC.slug: _meta(30)},
        None,
        http_get=net,
        requests_per_store=80,
        min_gap_s=1.0,  # floor: run() then rides the (fake-clock) shared throttle
        sleep=sleep,
        store_overrides={REC.slug: (3.0, 10)},
    )
    row = out["stores"][0]
    # budget 10 plus the uncounted robots.txt request; not the run-wide 80
    assert row["requests"] == 11 and row["status"] == df.PARTIAL
    assert min(sleeps[1:]) >= 2.99  # every gap after the first request is the widened 3 s
    with pytest.raises(ValueError):
        df.run([REC.slug], {}, None, http_get=net, store_overrides={REC.slug: (0.5, 10)})


def _fake_clock_run(monkeypatch, net, override, requests_per_store=60, raised=None):
    """df.run on REC (libas) with a fake clock; returns (row, sleeps)."""
    sleeps: list[float] = []
    clock = [0.0]

    def sleep(s: float) -> None:
        sleeps.append(s)
        clock[0] += s

    monkeypatch.setattr(
        rf, "GLOBAL_THROTTLE", rf.DomainThrottle(clock=lambda: clock[0], sleep=sleep)
    )
    if raised is not None:
        monkeypatch.setattr(df, "RAISED_BUDGET_STORES", raised)
    out = df.run(
        [REC.slug],
        {REC.slug: _meta(30)},
        None,
        http_get=net,
        requests_per_store=requests_per_store,
        min_gap_s=1.0,
        sleep=sleep,
        product_requests_per_store=500,
        store_overrides={REC.slug: override},
    )
    return out["stores"][0], sleeps


def _many_new() -> dict[str, str]:
    sm = {f"h{i}": "2026-11-01T00:00:00+00:00" for i in range(1, 31)}
    sm.update({f"h{i}": "2026-11-01T00:00:00+00:00" for i in range(100, 300)})  # 200 new
    return sm


@pytest.mark.usefixtures("per_handle_only")
def test_libas_override_raises_the_budget_above_the_run_default(monkeypatch) -> None:
    row, _ = _fake_clock_run(monkeypatch, Net(delta_handler(_many_new())), (2.0, 70))
    # 70, not the run's 60, plus the uncounted robots.txt request
    assert row["budget"] == 70 and row["requests"] == 71 and row["stop_on_first_429"]
    assert row["status"] == df.PARTIAL


@pytest.mark.usefixtures("per_handle_only")
def test_a_raised_budget_never_exceeds_the_store_ceiling(monkeypatch) -> None:
    row, _ = _fake_clock_run(monkeypatch, Net(delta_handler(_many_new())), (2.0, 500))
    assert row["budget"] == 70 and row["requests"] == 71


@pytest.mark.usefixtures("per_handle_only")
def test_an_unlisted_store_override_still_cannot_raise_the_budget(monkeypatch) -> None:
    row, _ = _fake_clock_run(
        monkeypatch, Net(delta_handler(_many_new())), (2.0, 70), raised={}
    )
    assert row["budget"] == 60 and row["requests"] == 61 and not row["stop_on_first_429"]


@pytest.mark.usefixtures("per_handle_only")
def test_a_raised_budget_store_stops_on_its_first_429_without_waiting(monkeypatch) -> None:
    base = delta_handler(_many_new())

    def handler(url: str) -> rf.HttpResponse:
        if url.endswith("/products/h105.js"):  # a short Retry-After normally earns one retry
            return rf.HttpResponse(429, {"retry-after": "5"}, "")
        return base(url)

    net = Net(handler)
    row, sleeps = _fake_clock_run(monkeypatch, net, (2.0, 70))
    assert row["status"] == df.PARTIAL and "429" in row["detail"]
    assert net.count("/products/h105.js") == 1  # no retry
    assert 5.0 not in sleeps  # no Retry-After wait
    assert row["http_429"] == 1


@pytest.mark.usefixtures("per_handle_only")
def test_a_lowered_budget_store_keeps_its_one_retry_after_wait(monkeypatch) -> None:
    state = {"n": 0}
    base = delta_handler(_many_new())

    def handler(url: str) -> rf.HttpResponse:
        if url.endswith("/products/h105.js"):
            state["n"] += 1
            if state["n"] == 1:
                return rf.HttpResponse(429, {"retry-after": "5"}, "")
        return base(url)

    net = Net(handler)
    row, sleeps = _fake_clock_run(monkeypatch, net, (2.0, 50))
    assert not row["stop_on_first_429"] and row["budget"] == 50
    assert net.count("/products/h105.js") == 2 and 5.0 in sleeps


def test_a_fetched_row_absent_from_the_sitemap_is_counted_not_dropped() -> None:
    """A renamed handle: id 2 is fetched this run but its OLD handle h2 left the sitemap. The
    builder keeps it (a fetched product is listed) and reports it as sitemap_absent_refetched."""
    prev = _prev("s", range(1, 11))
    res = _build(_partial(_handles(1, *range(3, 11)), products=[prod(2)]), prev)  # 9/10 listed
    r = store_rep(res, "s")
    assert r["sitemap_note"] == "applied"
    assert (r["base_absent"], r["sitemap_dropped"], r["sitemap_absent_refetched"]) == (1, 0, 1)
    assert {x.article_id for x in res.state.rows} == {str(n) for n in range(1, 11)}
