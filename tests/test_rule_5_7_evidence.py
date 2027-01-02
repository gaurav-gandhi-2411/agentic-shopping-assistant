"""Section 5.7 end to end: the feed resolves renames, the sample gives a drop, a keep or a mixed result, the builder
acts on it. Evidence step (scripts/ops/drop_evidence.py, feed_pages.py) and builder. Hermetic: a fake shop, no network."""

from __future__ import annotations

import gzip
import json
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
sys.path.insert(0, str(Path(__file__).parent))
import feed_pages as fp  # noqa: E402
import incremental_build as ib  # noqa: E402
import refresh_feed as rf  # noqa: E402
from test_drop_evidence import (  # noqa: E402
    DOM,
    GONE,
    NOW,
    SLUG,
    Shop,
    _collect,
    _fetch,
    _page,
    _split,
    _stores,
)
from test_incremental_build import FakeEmbedder, store_rep  # noqa: E402
from test_incremental_sitemap_drop import _prepare, _prev  # noqa: E402

from src.refresh import drop_rule as rule  # noqa: E402
from src.refresh import incremental as inc  # noqa: E402
from src.refresh import unlisted as ul  # noqa: E402

FEED_1 = "products.json?limit=250&page=1"
FEED_2 = "products.json?limit=250&page=2"
NOT_READ = {"meta": {"crawl": "partial", "next_page": 1, "handles": {}}, "pages": 0}  # the fetch did not read the feed


def _product(i: int, handle: str, available: bool = True) -> dict[str, Any]:
    return {"id": i, "handle": handle, "title": f"t{i}", "variants": [{"available": available, "price": "10.0"}]}


def _sitemap(tmp: Path, handles: list[str], products: list[dict] | None = None) -> None:
    """The store's complete sitemap, and the feed pages the fetch saved (none when it did not read the feed)."""
    body = {"handles": {h: "t" for h in handles}, "read_at": NOW.isoformat()}
    (tmp / f"{SLUG}__sitemap.json.gz").write_bytes(gzip.compress(json.dumps(body).encode()))
    for f in tmp.glob(f"{SLUG}__p*.json.gz"):
        f.unlink()
    if products:
        (tmp / f"{SLUG}__p0001.json.gz").write_bytes(gzip.compress(json.dumps({"products": products}).encode()))


def _held(n: int = 40) -> list[str]:
    return [f"h{i}" for i in range(1, n + 1)]


def _build(tmp: Path, evidence: dict[str, Any], fetch: dict[str, Any] | None = None) -> Any:
    rule.write_evidence(evidence, tmp / "e.json")
    feeds = ib.load_feeds(fetch or _fetch(), tmp, _stores(tmp / "e.json"))
    return inc.build_incremental(feeds, _prev(SLUG, range(1, 101)), _prepare, FakeEmbedder(), now=NOW)


def _asked(shop: Shop) -> set[str]:
    return {u.rsplit("/", 1)[1] for u in shop.urls if "/products/" in u}


@pytest.fixture(autouse=True)
def _small_feed_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rf, "FEED_PAGE_SIZE", 20)  # a feed page of 20 products keeps the fixtures small


# --- 1. renames are resolved before the candidates are formed ------------------------------------------


def test_a_renamed_product_the_feed_shows_is_kept_and_never_sampled(tmp_path: Path) -> None:
    renamed = [_product(i, f"n{i}") for i in range(41, 61)]
    _sitemap(tmp_path, [*_held(), *[f"n{i}" for i in range(41, 61)]], renamed)
    out, report = _collect(tmp_path, shop := Shop(), _fetch())
    (line,) = report["stores"]
    assert (line["renamed"], line["candidates"]) == (20, 40)
    assert _asked(shop) == {f"h{i}" for i in range(61, 101)}
    assert out[SLUG]["sample"]["candidates"] == sorted(str(i) for i in range(61, 101))


def test_a_rename_older_than_seven_days_in_the_evidence_does_not_resolve(tmp_path: Path) -> None:
    _sitemap(tmp_path, [*_held(), *[f"n{i}" for i in range(41, 61)]])
    entry = {"previous_listed": 100, "sample": None, "feed": {
        "next_page": 2, "started": (NOW - timedelta(days=6)).isoformat(), "done": "",
        "seen": {str(i): [f"n{i}", True, (NOW - d).isoformat()] for i, d in
                 [(41, timedelta(days=6)), (42, timedelta(days=8))]},
    }}  # fmt: skip
    _, report = _collect(tmp_path, Shop(), _fetch(**NOT_READ, budget=10, requests=10), {SLUG: entry})
    assert report["stores"][0]["renamed"] == 1  # 41 resolves, 42 does not


def test_the_feed_is_read_to_its_end_inside_the_stores_cap_and_the_renames_resolve(tmp_path: Path) -> None:
    _sitemap(tmp_path, [*_held(), *[f"n{i}" for i in range(41, 61)]])
    feed = {FEED_1: rf.HttpResponse(200, {}, json.dumps({"products": [_product(i, f"n{i}") for i in range(41, 61)]})),
            FEED_2: rf.HttpResponse(200, {}, json.dumps({"products": []}))}  # fmt: skip
    # 1 request left in the cap: page 1 only, the feed is not read to its end
    out, report = _collect(tmp_path, one := Shop(**feed), _fetch(**NOT_READ, budget=11, requests=10))
    (line,) = report["stores"]
    assert [u.rsplit("/", 1)[1] for u in one.urls] == [FEED_1] and line["feed"] == "page 2 next"
    assert (line["renamed"], line["verdict"], line["sampled"]) == (20, ul.FEED_NOT_READ, 0)
    assert out[SLUG]["sample"] is None  # nothing is asked before the feed was read
    assert [r["status"] for r in report["rows"]] == [fp.STATUS + "200"]  # it counts against the cap like any request
    # the next run goes on at page 2, reads it to its end, then samples the 40 rows that are still unresolved
    later, report = _collect(tmp_path, two := Shop(**feed), _fetch(**NOT_READ), out, now=NOW + timedelta(hours=9))
    assert [u.rsplit("/", 1)[1] for u in two.urls][0] == FEED_2 and len(two.urls) == 41
    assert report["stores"][0]["feed"] == "read" and report["stores"][0]["verdict"] == rule.PASSED
    assert later[SLUG]["feed"]["done"]


def test_the_feed_pages_are_saved_for_the_build_of_the_same_run(tmp_path: Path) -> None:
    _sitemap(tmp_path, [*_held(), *[f"n{i}" for i in range(41, 61)]])
    page = json.dumps({"products": [_product(i, f"n{i}") for i in range(41, 61)]})
    _collect(tmp_path, Shop(**{FEED_1: rf.HttpResponse(200, {}, page)}), _fetch(**NOT_READ, budget=11, requests=10))
    (saved,) = tmp_path.glob(f"{SLUG}__p*.json.gz")
    assert len(json.loads(gzip.decompress(saved.read_bytes()))["products"]) == 20


@pytest.mark.parametrize(
    "answer",
    [rf.HttpResponse(429, {}, ""), rf.HttpResponse(500, {}, ""), rf.HttpResponse(200, {}, "not json"), rf.NetworkError("x")],
)
def test_a_feed_that_cannot_be_read_stops_the_reading_and_nothing_is_sampled(tmp_path: Path, answer: Any) -> None:
    _sitemap(tmp_path, _held())
    out, report = _collect(tmp_path, shop := Shop(**{FEED_1: answer}), _fetch(**NOT_READ))
    assert len(shop.urls) == 1 and report["stores"][0]["verdict"] == ul.FEED_NOT_READ
    assert out[SLUG]["sample"] is None and out[SLUG]["feed"]["done"] == ""


def test_the_pages_end_at_the_page_cap_of_the_store(tmp_path: Path) -> None:
    _sitemap(tmp_path, _held())
    cap = rf.HttpResponse(400, {}, "Limit exceeds")
    out, _ = _collect(tmp_path, Shop(**{FEED_1: cap}), _fetch(**NOT_READ))
    assert out[SLUG]["feed"]["done"]  # 25,000 products: the most that a feed returns


def test_nothing_drops_as_a_block_before_the_feed_was_read(tmp_path: Path) -> None:
    _sitemap(tmp_path, _held(), [_product(1, "h1")])
    out, _ = _collect(tmp_path, Shop(), _fetch())
    assert out[SLUG]["sample"]["candidates"]  # the evidence is complete...
    assert len(_build(tmp_path, out).state.rows) == 40
    stale = {**out[SLUG], "feed": {**out[SLUG]["feed"], "started": (NOW - timedelta(days=8)).isoformat()}}
    res = _build(tmp_path, {SLUG: stale})  # ...but a feed read 8 days ago is too old to protect renamed rows
    assert len(res.state.rows) == 100
    assert store_rep(res, SLUG)["corroboration"] == ul.FEED_NOT_READ


# --- 2/3. the result of the sample ----------------------------------------------------------------------


def test_a_drop_result_drops_the_candidates_and_the_report_counts_nothing_unresolved(tmp_path: Path) -> None:
    _sitemap(tmp_path, _held(), [_product(1, "h1")])
    out, _ = _collect(tmp_path, Shop(), _fetch())
    res = _build(tmp_path, out)
    rep = store_rep(res, SLUG)
    assert (len(res.state.rows), rep["sitemap_dropped"], rep["unresolved"], rep["kept_unlisted"]) == (40, 60, 0, 0)


def test_a_keep_result_keeps_the_candidates_marks_them_and_asks_nothing_for_thirty_days(tmp_path: Path) -> None:
    _sitemap(tmp_path, _held())
    out, report = _collect(tmp_path, shop := Shop(_page("InStock")), _fetch())
    assert report["stores"][0]["verdict"] == ul.KEPT and len(shop.urls) == 40
    assert out[SLUG]["sample"] is None and set(out[SLUG]["kept"]) == {str(i) for i in range(41, 101)}
    rep = store_rep(_build(tmp_path, out), SLUG)
    assert (rep["sitemap_dropped"], rep["kept_unlisted"], rep["unresolved"], rep["retained"]) == (0, 60, 0, 100)
    _, report = _collect(tmp_path, soon := Shop(), _fetch(), out, now=NOW + timedelta(days=29))
    assert soon.urls == [] and report["stores"] == []  # no candidates in that time
    _, report = _collect(tmp_path, again := Shop(_page("InStock")), _fetch(), out, now=NOW + timedelta(days=31))
    assert len(again.urls) == 40 and report["stores"][0]["verdict"] == ul.KEPT  # verified again


def test_a_mixed_store_drops_and_keeps_row_by_row_and_the_alert_stays_open(tmp_path: Path) -> None:
    _sitemap(tmp_path, _held(), [_product(1, "h1")])
    out, report = _collect(tmp_path, shop := _split(), _fetch())
    assert report["stores"][0]["verdict"] == ul.MIXED and len(shop.urls) == 60  # every candidate, on its own
    res = _build(tmp_path, out)
    rep = store_rep(res, SLUG)
    assert (len(res.state.rows), rep["sitemap_dropped"], rep["kept_unlisted"], rep["unresolved"]) == (70, 30, 30, 0)
    assert rep["sitemap_note"] == "not_corroborated" and rep["corroboration"] == ul.MIXED  # the alert


def test_a_mixed_row_that_stays_unverifiable_after_its_retry_stays_and_counts_unresolved(tmp_path: Path) -> None:
    _sitemap(tmp_path, _held(), [_product(1, "h1")])
    bad = {f"h{i}": rf.NetworkError("down") for i in range(41, 51)}
    shop = Shop(GONE, **{f"h{i}": _page("InStock") for i in range(51, 101, 2)}, **bad)
    out, _ = _collect(tmp_path, shop, _fetch())
    out, _ = _collect(tmp_path, Shop(GONE, **{f"h{i}": rf.NetworkError("down") for i in range(41, 51)}), _fetch(), out,
                      now=NOW + timedelta(hours=9))  # fmt: skip
    rep = store_rep(_build(tmp_path, out), SLUG)
    assert rep["unresolved"] == 10 and rep["kept_unlisted"] == 25 and rep["sitemap_dropped"] == 25


def test_a_late_rename_is_replaced_by_another_candidate_and_the_rest_is_checked_row_by_row(tmp_path: Path) -> None:
    first = ul.in_order(sorted(str(i) for i in range(41, 101)))[0]
    _sitemap(tmp_path, [*_held(), f"n{first}"], [_product(1, "h1")])
    body = f'<script>var meta = {{"product":{{"id":{first},"gid":"x"}}}};</script>' + _page("InStock").body
    shop = Shop(**{
        f"h{first}": rf.HttpResponse(301, {"location": f"https://{DOM}/products/n{first}"}, ""),
        f"n{first}": rf.HttpResponse(200, {}, body),
    } | {})  # fmt: skip
    shop.answer = GONE
    out, report = _collect(tmp_path, shop, _fetch(budget=80))  # the renamed link's redirect costs a second request
    sample = out[SLUG]["sample"]
    renamed = next(x for x in sample["links"] if x["article_id"] == first)
    assert renamed["outcome"] == ul.RENAME and renamed["new_handle"] == f"n{first}"
    assert len([x for x in sample["links"] if x["outcome"] == ul.REMOVABLE]) == 59
    assert report["stores"][0]["verdict"] == ul.MIXED  # a drop result, but not as a block
    res = _build(tmp_path, out)
    row = next(r for r in res.state.rows if r.article_id == first)
    assert row.row["pdp_handle"] == f"n{first}" and len(res.state.rows) == 41  # 40 listed + the renamed one


def test_a_candidate_the_feed_shows_sold_out_is_not_sampled_and_leaves_by_the_sold_out_rule(tmp_path: Path) -> None:
    _sitemap(tmp_path, _held(), [_product(41, "h41", available=False), _product(1, "h1")])
    out, report = _collect(tmp_path, shop := Shop(), _fetch())
    assert "h41" not in _asked(shop) and report["stores"][0]["feed_sold_out"] == 1
    res = _build(tmp_path, out)
    assert len(res.state.rows) == 40 and store_rep(res, SLUG)["sitemap_dropped"] == 59


# --- 7. samples drawn under 5.4 ------------------------------------------------------------------------


def _old_sample(asked: int) -> dict[str, Any]:
    ids = sorted(str(i) for i in range(41, 101))
    links = [
        {"article_id": a, "handle": f"h{a}", "status": "404" if k < asked else "", "tries": int(k < asked),
         "at": NOW.isoformat() if k < asked else ""}
        for k, a in enumerate(ids[:40])
    ]  # fmt: skip
    return {"candidates": ids, "links": links}


def test_an_open_sample_drawn_under_5_4_is_finished_under_5_4_and_still_drops(tmp_path: Path) -> None:
    _sitemap(tmp_path, _held(), [_product(1, "h1")])
    old = {SLUG: {"previous_listed": 40, "sample": _old_sample(30)}}
    out, report = _collect(tmp_path, shop := Shop(), _fetch(), old)
    sample = out[SLUG]["sample"]
    assert "rule" not in sample and len(shop.urls) == 10 and report["stores"][0]["verdict"] == rule.PASSED
    assert len(_build(tmp_path, out).state.rows) == 40


def test_a_new_sample_carries_the_rule_field_and_the_fixed_seed(tmp_path: Path) -> None:
    _sitemap(tmp_path, _held(), [_product(1, "h1")])
    out, _ = _collect(tmp_path, Shop(), _fetch())
    assert out[SLUG]["sample"]["rule"] == "5.7" and ul.SEED == 20261231


def test_a_failed_5_4_sample_gives_way_to_a_fresh_one_under_5_7(tmp_path: Path) -> None:
    _sitemap(tmp_path, _held(), [_product(1, "h1")])
    failed = _old_sample(40)
    for x in failed["links"][:10]:
        x["status"] = "200"  # 30 of 40 dead: failed
    out, report = _collect(tmp_path, shop := Shop(), _fetch(), {SLUG: {"previous_listed": 40, "sample": failed}})
    assert out[SLUG]["sample"]["rule"] == "5.7" and len(shop.urls) == 40 and report["stores"][0]["verdict"] == rule.PASSED


# --- the feed pages' own code -------------------------------------------------------------------------


def test_seen_in_reads_id_handle_and_stock() -> None:
    got = fp.seen_in([_product(1, "A%20b"), _product(2, "c", available=False), {"handle": "no-id"}, "junk"])  # type: ignore[list-item]
    assert got["2"] == ("c", False) and set(got) == {"1", "2"}


def test_a_feed_is_read_by_the_fetch_only_when_it_went_from_the_first_page_to_the_end() -> None:
    whole = {"meta": {"crawl": "complete", "next_page": 4}, "mode": "sitemap+crawl", "pages": 3}
    assert fp.read_by_the_fetch(whole)
    assert not fp.read_by_the_fetch({**whole, "meta": {"crawl": "complete", "next_page": 9}})  # began later
    assert not fp.read_by_the_fetch({**whole, "meta": {"crawl": "partial", "next_page": 4}})
    assert not fp.read_by_the_fetch({**whole, "mode": "delta"})
    assert not fp.read_by_the_fetch({**whole, "pages": 0, "meta": {"crawl": "complete", "next_page": 1}})


def _mixed_plan(dropped: set[str], candidates: set[str]) -> inc.SitemapPlan:
    return inc.SitemapPlan(dropped, inc.APPLIED, listed=790, candidates=candidates,
                           triggers=["listed_below_previous"], corroboration=ul.MIXED)  # fmt: skip


def test_a_mixed_store_keeps_its_frozen_count_while_a_candidate_is_unresolved() -> None:
    # Held 850, listed 790, previous 1000: only trigger (a) holds. 60 candidates, 10 proven. If the count
    # moved to 790, the next run would find no trigger and drop the other 50 on absence alone.
    cands = {f"a{i}" for i in range(60)}
    proven = {f"a{i}" for i in range(10)}
    assert not inc.frozen_count_moves(True, _mixed_plan(proven, cands))
    assert rule.next_previous(1000, 790, executed=False, candidates=60) == 1000
    assert rule.triggers(840, 790, 1000, 50) == ["listed_below_previous"]  # so the next run stays triggered


def test_the_count_moves_once_every_candidate_of_a_mixed_store_was_dropped() -> None:
    cands = {f"a{i}" for i in range(12)}
    assert inc.frozen_count_moves(True, _mixed_plan(set(cands), cands))
    assert not inc.frozen_count_moves(False, _mixed_plan(set(cands), cands))  # not published: never


def test_a_passed_store_moves_the_count_and_a_kept_one_does_not() -> None:
    cands = {"a", "b"}
    passed = inc.SitemapPlan(set(cands), inc.APPLIED, candidates=cands, corroboration=rule.PASSED)
    kept = inc.SitemapPlan(set(), "not_corroborated", candidates=cands, corroboration=ul.KEPT)
    assert inc.frozen_count_moves(True, passed)
    assert not inc.frozen_count_moves(False, passed)
    assert not inc.frozen_count_moves(True, kept)
