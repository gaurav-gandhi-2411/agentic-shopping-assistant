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
        slug, str(n), "hash", row, np.zeros(st.TEXT_DIM, np.float32), np.zeros(st.CLIP_DIM, np.float32)
    )


def _prev(slug: str, ids: range, **kw: str | None) -> st.IndexState:
    return st.IndexState([_row(slug, n, **kw) for n in ids], {slug: "ok"}, "t", {})


def _build(feed: inc.FeedStore, prev: st.IndexState):
    return inc.build_incremental([feed], prev, _prepare, FakeEmbedder())


def _partial(
    handles: set[str] | None, complete: bool = True, products: list[dict] | None = None
) -> inc.FeedStore:
    products = products or []
    return inc.FeedStore(
        "s",
        inc.PARTIAL,
        products,
        incremental=True,
        sitemap_handles=None if handles is None else frozenset(handles),
        sitemap_complete=complete,
    )


def _handles(*ns: int) -> set[str]:
    return {f"h{n}" for n in ns}


def test_partial_store_drops_absent_handles_keeps_the_rest_and_logs_per_store() -> None:
    prev = _prev("s", range(1, 101))  # 100 served rows
    res = _build(_partial(_handles(*range(1, 81))), prev)  # 20 handles left the sitemap
    r = store_rep(res, "s")
    assert (r["served_rows"], r["sitemap_dropped"], r["retained"], r["kept"]) == (100, 20, 80, 80)
    assert r["dropped"] == 20 and r["carried_over"] == 0 and r["fetched"] == 0
    kept = {x.article_id for x in res.state.rows}
    assert kept == {str(n) for n in range(1, 81)}
    assert res.report["totals"]["sitemap_dropped"] == 20
    assert res.report["warnings"] == []


def test_mohanlalsons_like_store_drops_most_rows_without_tripping_the_shrink_guard() -> None:
    """1,733 served, 114 still in the sitemap (the architect's figure): the verified drop of
    ~93% must not be undone by the shrink guard (which would carry all 1,733 rows over)."""
    prev = _prev("s", range(1, 1734))
    res = _build(_partial(_handles(*range(1, 115))), prev)
    r = store_rep(res, "s")
    assert (r["served_rows"], r["sitemap_dropped"], r["kept"]) == (1733, 1619, 114)
    assert r["carry_reason"] == "" and r["sitemap_note"] == "large_drop"
    assert len(res.report["warnings"]) == 1 and "LARGE" in res.report["warnings"][0]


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
        ({"zzz1", "zzz2"}, True, "no_handle_overlap"),  # handle key mismatch: never wipe a store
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
    res = _build(_partial(_handles(*range(1, 11))), state)
    r = store_rep(res, "s")
    assert (r["sitemap_dropped"], r["kept"]) == (20, 20)  # 20 absent dropped; 10 listed + 10 unknown kept


def test_ok_store_behaviour_is_unchanged_by_a_sitemap_set() -> None:
    """The rule is for PARTIAL stores only: an ok feed ignores sitemap_handles."""
    prev = _prev("s", range(1, 51))
    feed = inc.FeedStore(
        "s", inc.OK, [prod(1)], sitemap_handles=frozenset(_handles(1)), sitemap_complete=True
    )
    res = _build(feed, prev)
    r = store_rep(res, "s")
    assert r["sitemap_dropped"] == 0 and r["sitemap_note"] == "" and r["served_rows"] == 50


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
        "handles": {f"h{i}": [str(i), "2026-10-01T00:00:00+00:00", "2026-11-01T00:00:00+00:00"] for i in range(1, n + 1)},
    }


def test_fetch_store_writes_full_sitemap_handles_and_flags_complete(tmp_path: Path) -> None:
    sm = {f"h{i}": "2026-11-01T00:00:00+00:00" for i in range(1, 31)}
    row = df.fetch_store(fetcher(Net(delta_handler(sm))), REC, _meta(30), 80, tmp_path)
    assert row["sitemap_complete"] is True and "_sitemap_handles" not in row
    got = json.loads(gzip.decompress((tmp_path / df.SITEMAP_FILE.format(slug=REC.slug)).read_bytes()))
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
    for bad in ("mohanlalsons", "mohanlalsons=0.5:40", "mohanlalsons=3:0", "nope=3:4", "mohanlalsons=x:4"):
        with pytest.raises(ValueError):
            df.parse_store_overrides([bad])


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
