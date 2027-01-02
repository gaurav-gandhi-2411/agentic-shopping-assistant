"""scripts/ops/drop_evidence.py: the evidence of triggered stores, over several runs. Hermetic."""

from __future__ import annotations

import copy
import gzip
import json
import sys
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
sys.path.insert(0, str(Path(__file__).parent))
import drop_evidence as de  # noqa: E402
import incremental_build as ib  # noqa: E402
import refresh_feed as rf  # noqa: E402
from test_incremental_build import FakeEmbedder, store_rep  # noqa: E402
from test_incremental_sitemap_drop import CH_OK, _prepare, _prev  # noqa: E402

from src.config.store_registry import STORE_REGISTRY  # noqa: E402
from src.refresh import drop_rule as rule  # noqa: E402
from src.refresh import incremental as inc  # noqa: E402
from src.refresh import state as st  # noqa: E402
from src.refresh import unlisted as ul  # noqa: E402

SLUG = "libas"
DOM = STORE_REGISTRY[SLUG].domain
NOW = datetime(2026, 12, 30, 6, 0, tzinfo=timezone.utc)
GONE = rf.HttpResponse(404, {}, "")
LIVE = rf.HttpResponse(200, {}, "")


class Shop:
    """Answers every product link with ``answer`` (or ``odd[handle]``); records what was asked."""

    def __init__(self, answer: rf.HttpResponse = GONE, **odd: Any) -> None:
        self.answer, self.odd = answer, odd
        self.urls: list[str] = []

    def __call__(self, url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        self.urls.append(url)
        got = self.odd.get(url.rsplit("/", 1)[1], self.answer)
        if isinstance(got, Exception):
            raise got
        return got


def _split() -> Shop:
    """Every second product of 41..100 is live and in stock, the others are gone: neither result is reachable."""
    return Shop(GONE, **{f"h{i}": _page("InStock") for i in range(41, 101, 2)})


def _listing(tmp: Path, listed: Iterable[int], products: list[dict] | None = None) -> None:
    body = {"handles": {f"h{i}": "t" for i in listed}, "read_at": NOW.isoformat()}
    (tmp / f"{SLUG}__sitemap.json.gz").write_bytes(gzip.compress(json.dumps(body).encode()))
    if products:
        (tmp / f"{SLUG}__p0001.json.gz").write_bytes(
            gzip.compress(json.dumps({"products": products}).encode())
        )


def _fetch(budget: int = 70, requests: int = 10, reserved: int = 0, **kw: Any) -> dict[str, Any]:
    # Section 5.7: a drop needs the store's feed read to its end; here the fetch did, from page 1 (one page).
    row = {
        "slug": SLUG, "status": "partial", "meta": {"crawl": "complete", "next_page": 2, "handles": {}},
        "mode": "sitemap+crawl", "pages": 1,
        "budget": budget, "requests": requests, "reserved": reserved, "sitemap_complete": True,
        "sitemap_children": CH_OK, "robots_txt": {DOM: ""}, **kw,
    }  # fmt: skip
    return {"requests_per_store": 60, "stores": [row]}


def _rows(n: int) -> list[tuple[str, str, str, dict]]:
    return [(r.store, r.article_id, r.content_hash, r.row) for r in _prev(SLUG, range(1, n + 1)).rows]


def _stores(path: Path) -> dict[str, dict[str, Any]]:
    stores, damaged = rule.read_evidence(path)
    assert damaged == []
    return stores


def _collect(
    tmp: Path, shop: Shop, fetch: dict, evidence: dict | None = None, held: int = 100,
    now: datetime = NOW,
) -> tuple[dict, dict]:  # fmt: skip
    th = rf.DomainThrottle(clock=lambda: 0.0, sleep=lambda s: None)
    return de.collect(fetch, tmp, _rows(held), evidence or {}, lambda: now, shop, th)


def test_an_untriggered_store_is_not_asked_anything(tmp_path: Path) -> None:
    _listing(tmp_path, range(1, 81))
    out, report = _collect(tmp_path, shop := Shop(), _fetch())
    assert shop.urls == [] and report["stores"] == []
    assert out == {SLUG: {"previous_listed": 80, "sample": None}}


def test_a_triggered_store_gets_forty_fixed_links(tmp_path: Path) -> None:
    _listing(tmp_path, range(1, 41))
    out, report = _collect(tmp_path, shop := Shop(), _fetch())
    again, _ = _collect(tmp_path, Shop(), _fetch())
    assert out == again and len(shop.urls) == len(set(shop.urls)) == 40
    sample = out[SLUG]["sample"]
    assert sample["candidates"] == sorted(str(i) for i in range(41, 101))
    assert {x["article_id"] for x in sample["links"]} <= set(sample["candidates"])
    (line,) = report["stores"]
    assert (line["verdict"], line["open"], line["statuses"]) == (rule.PASSED, 0, {"removable": 40})
    assert sample["rule"] == "5.7" and sample["mixed"] == ""


def test_the_sample_continues_in_the_next_run_with_the_same_links(tmp_path: Path) -> None:
    _listing(tmp_path, range(1, 41))
    first, report = _collect(tmp_path, one := Shop(), _fetch(budget=40, requests=10, reserved=6))
    assert len(one.urls) == 24 and report["stores"][0]["verdict"] == rule.OPEN
    later = NOW + timedelta(hours=9)
    second, report = _collect(tmp_path, two := Shop(), _fetch(), first, now=later)
    assert len(two.urls) == 16 and not set(one.urls) & set(two.urls)
    assert report["stores"][0]["verdict"] == rule.PASSED
    assert second[SLUG]["sample"]["candidates"] == first[SLUG]["sample"]["candidates"]
    _, _ = _collect(tmp_path, three := Shop(), _fetch(), second, now=later)
    assert three.urls == []  # it has its result


def test_the_requests_set_aside_for_the_other_samples_are_not_used(tmp_path: Path) -> None:
    _listing(tmp_path, range(1, 41))
    out, _ = _collect(tmp_path, shop := Shop(), _fetch(budget=40, requests=34, reserved=6))
    assert shop.urls == []
    assert out[SLUG]["sample"] is None  # drawn again next run, from that run's candidates


def test_an_unverifiable_link_is_asked_once_more_in_a_later_run(tmp_path: Path) -> None:
    _listing(tmp_path, range(1, 41))
    broken = Shop(rf.NetworkError("down"))
    first, report = _collect(tmp_path, broken, _fetch())
    assert len(broken.urls) == 40 and report["stores"][0]["open"] == 40  # no retry in the same run
    second, report = _collect(tmp_path, again := Shop(rf.NetworkError("down")), _fetch(), first)
    # The retry failed too: no result can be reached any more, so the other 20 candidates are asked on their own.
    assert len(again.urls) == 60 and report["stores"][0]["verdict"] == ul.MIXED
    _, _ = _collect(tmp_path, third := Shop(), _fetch(), second)
    assert len(third.urls) == 20  # their retry; the 40 that stayed unverifiable after theirs are not asked again


def test_a_429_stops_the_store_and_leaves_the_rest_open(tmp_path: Path) -> None:
    _listing(tmp_path, range(1, 41))
    out, _ = _collect(tmp_path, shop := Shop(rf.HttpResponse(429, {}, "")), _fetch())
    links = out[SLUG]["sample"]["links"]
    assert len(shop.urls) == 1 and [x["tries"] for x in links] == [1]  # the others were never sent
    _, _ = _collect(tmp_path, shop := Shop(), _fetch(http_429=1))
    assert shop.urls == []  # the fetch was told to stop


def test_an_expired_sample_is_drawn_again_from_todays_candidates(tmp_path: Path) -> None:
    _listing(tmp_path, range(1, 41))
    old, _ = _collect(tmp_path, Shop(), _fetch(budget=40, requests=10, reserved=6))  # 24 of its 40 links
    _listing(tmp_path, range(1, 31))
    in_time = NOW + timedelta(days=7)
    kept, _ = _collect(tmp_path, soon := Shop(), _fetch(), old, now=in_time)
    assert len(soon.urls) == 16 and kept[SLUG]["sample"]["candidates"] == old[SLUG]["sample"]["candidates"]
    new, _ = _collect(tmp_path, later := Shop(), _fetch(), old, now=in_time + timedelta(seconds=1))
    assert len(later.urls) == 40 and len(new[SLUG]["sample"]["candidates"]) == 70


def test_a_renamed_product_is_no_candidate(tmp_path: Path) -> None:
    renamed = [{"id": i, "handle": f"h{i - 40}"} for i in range(41, 101)]
    _listing(tmp_path, range(1, 61), renamed)
    _, report = _collect(tmp_path, shop := Shop(), _fetch())
    assert shop.urls == [] and report["stores"] == []


@pytest.mark.parametrize(
    "change",
    [
        {"sitemap_complete": False},
        {"sitemap_children": [{**CH_OK[0], "status": 503}]},
        {"sitemap_children": [{**CH_OK[0], "parsed": False}]},
    ],
)
def test_without_a_complete_listing_the_evidence_is_kept_as_it_is(
    tmp_path: Path, change: dict
) -> None:
    _listing(tmp_path, range(1, 41))
    old, _ = _collect(tmp_path, Shop(), _fetch())
    for before in ({}, old):
        out, report = _collect(tmp_path, shop := Shop(), _fetch(**change), copy.deepcopy(before))
        assert out == before and shop.urls == [] and report["stores"] == []


def test_the_builder_drops_exactly_what_the_evidence_covers(tmp_path: Path) -> None:
    """The whole path: collect, write, read, build. The pool is the builder's own candidates."""
    _listing(tmp_path, range(1, 41))
    fetch = _fetch()
    found, _ = _collect(tmp_path, Shop(), fetch)
    rule.write_evidence(found, tmp_path / "e.json")
    for evidence, kept in ((_stores(tmp_path / "e.json"), 40), ({}, 100)):
        feeds = ib.load_feeds(fetch, tmp_path, evidence)
        res = inc.build_incremental(
            feeds, _prev(SLUG, range(1, 101)), _prepare, FakeEmbedder(), now=NOW
        )
        assert store_rep(res, SLUG)["kept"] == len(res.state.rows) == kept
        assert res.state.store_meta[SLUG]["previous_listed"] == 40


def test_a_sampled_row_that_was_listed_again_counts_for_neither_result(tmp_path: Path) -> None:
    """Section 5.7: the sample that passed is mixed now, and every row drops or stays on its own answer."""
    _listing(tmp_path, range(1, 41))
    first, _ = _collect(tmp_path, Shop(), _fetch())
    back = [int(x["article_id"]) for x in first[SLUG]["sample"]["links"][:10]]
    _listing(tmp_path, [*range(1, 41), *back])
    second, report = _collect(tmp_path, asked := Shop(), _fetch(), first, now=NOW + timedelta(days=2))
    assert report["stores"][0]["verdict"] == ul.MIXED and len(asked.urls) == 20  # the 20 never asked
    left = [x for x in second[SLUG]["sample"]["links"] if x["outcome"] == ul.LEFT]
    assert sorted(int(x["article_id"]) for x in left) == sorted(back)
    rule.write_evidence(second, tmp_path / "e.json")
    feeds = ib.load_feeds(_fetch(), tmp_path, _stores(tmp_path / "e.json"))
    res = inc.build_incremental(feeds, _prev(SLUG, range(1, 101)), _prepare, FakeEmbedder(), now=NOW)
    assert len(res.state.rows) == 50  # the 50 rows still unlisted dropped, the 10 listed again and the 40 listed stay


def test_the_evidence_ends_when_no_trigger_holds(tmp_path: Path) -> None:
    """Section 5.2: the store leaves the rule, whatever its sample said."""
    _listing(tmp_path, range(1, 41))
    for shop in (Shop(), Shop(LIVE)):
        old, _ = _collect(tmp_path, shop, _fetch())
        _listing(tmp_path, range(1, 101))
        out, report = _collect(tmp_path, Shop(), _fetch(), old, now=NOW + timedelta(days=1))
        assert report["stores"] == [] and out[SLUG]["sample"] is None
        _listing(tmp_path, range(1, 41))


def test_a_day_without_candidates_does_not_end_a_sample_while_a_trigger_holds(tmp_path: Path) -> None:
    """The listing is still far below the last count, though it covers every row held."""
    _listing(tmp_path, range(1, 41))
    mixed, _ = _collect(tmp_path, _split(), _fetch(), {SLUG: {"previous_listed": 200, "sample": None}})
    assert mixed[SLUG]["sample"]["mixed"]
    _listing(tmp_path, range(1, 101))
    calm, report = _collect(tmp_path, Shop(), _fetch(), mixed, now=NOW + timedelta(days=1))
    assert report["stores"] == [] and calm[SLUG]["sample"]
    _listing(tmp_path, range(1, 41))
    _, report = _collect(tmp_path, shop := Shop(), _fetch(), calm, now=NOW + timedelta(days=2))
    # a row that leaves the sitemap again is a candidate again and is not covered by what was said before
    assert report["stores"][0]["verdict"] == ul.MIXED and len(shop.urls) == 60


def test_rows_that_are_gone_do_not_start_a_new_sample(tmp_path: Path) -> None:
    """Only 7 days, or a run without a trigger, end a sample: nothing is asked and nothing drops before."""
    _listing(tmp_path, range(1, 41))
    passed, _ = _collect(tmp_path, Shop(), _fetch())
    _listing(tmp_path, range(1, 21))
    out, report = _collect(tmp_path, shop := Shop(), _fetch(), passed, held=40, now=NOW + timedelta(days=1))
    assert shop.urls == [] and report["stores"][0]["verdict"] == ul.MIXED
    assert {x["outcome"] for x in out[SLUG]["sample"]["links"]} == {ul.LEFT}


@pytest.mark.parametrize("robots", [rf.HttpResponse(500, {}, ""), rf.HttpResponse(200, {}, "User-agent: *\nDisallow: /")])  # fmt: skip
def test_a_link_robots_txt_kept_back_was_not_tried(tmp_path: Path, robots: rf.HttpResponse) -> None:
    _listing(tmp_path, range(1, 41))
    out = None
    for _ in range(3):
        shop = Shop(**{"robots.txt": robots})
        out, report = _collect(tmp_path, shop, _fetch(robots_txt={}), out)
        assert [u.rsplit("/", 1)[1] for u in shop.urls] == ["robots.txt"]
        assert (report["stores"][0]["verdict"], report["stores"][0]["open"]) == (rule.OPEN, 40)


def test_a_store_that_told_the_fetch_to_stop_is_not_asked(tmp_path: Path) -> None:
    _listing(tmp_path, range(1, 41))
    fetch = _fetch(http_429=1)
    assert fetch["stores"][0]["sitemap_complete"]
    _, report = _collect(tmp_path, shop := Shop(), fetch)
    assert shop.urls == [] and report["stores"][0]["open"] == 40


# --- the file ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "damage",
    [
        lambda e: e["sample"]["links"].append(dict(e["sample"]["links"][0])),
        lambda e: e["sample"]["links"][0].update(article_id="999"),
        lambda e: e["sample"]["links"][0].update(article_id=e["sample"]["links"][1]["article_id"]),
        lambda e: e["sample"]["links"][0].update(at="2026-12-30T06:00:00"),
        lambda e: e["sample"]["links"][0].update(at=""),
        lambda e: e["sample"]["links"][0].update(tries=0),
        lambda e: e["sample"]["links"][0].pop("status"),
        lambda e: e["sample"]["links"][0].pop("handle"),
        *[lambda e, h=h: e["sample"]["links"][0].update(handle=h) for h in (None, "", 0, 10**30, True, [], ["x"], {}, "\ud800")],
        lambda e: e["sample"].pop("candidates"),
        lambda e: e.update(previous_listed=-1),
        lambda e: e.update(sample=[]),
        lambda e: e.pop("previous_listed"),
    ],
)
def test_a_damaged_entry_restarts_only_its_store(tmp_path: Path, damage: Any) -> None:
    _listing(tmp_path, range(1, 41))
    found, _ = _collect(tmp_path, Shop(), _fetch())
    rule.write_evidence(found, tmp_path / "e.json")
    assert _stores(tmp_path / "e.json") == found
    damage(found[SLUG])
    healthy = {"previous_listed": 7, "sample": None}
    rule.write_evidence({**found, "other": healthy}, tmp_path / "e.json")
    # the affected store starts again, the others keep what they have
    assert rule.read_evidence(tmp_path / "e.json") == ({"other": healthy}, [SLUG])


@pytest.mark.parametrize("text", ["", "[]", '{"version": 2, "stores": {}}', '{"version": 1}'])
def test_an_unreadable_file_restarts_every_store(tmp_path: Path, text: str) -> None:
    (tmp_path / "e.json").write_text(text, encoding="utf-8")
    assert rule.read_evidence(tmp_path / "e.json") == ({}, [rule.EVERY_STORE])


def test_a_file_that_is_not_text_or_not_there_restarts_every_store(tmp_path: Path) -> None:
    (tmp_path / "e.json").write_bytes(b"\x80\xff\x00PK")
    assert rule.read_evidence(tmp_path / "e.json") == ({}, [rule.EVERY_STORE])
    assert rule.read_evidence(tmp_path / "gone.json") == ({}, [rule.EVERY_STORE])
    (tmp_path / "deep.json").write_text("[" * 200_000, encoding="utf-8")  # RecursionError in the parser
    assert rule.read_evidence(tmp_path / "deep.json") == ({}, [rule.EVERY_STORE])


@pytest.mark.parametrize("text", ["", '{"version": 1, "stores": {"libas": {"sample": 3}}}'])
def test_the_run_goes_on_with_new_evidence_and_says_so(
    tmp_path: Path, text: str, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(de, "GAP_S", 1e-6)  # no real waiting between the pretend requests
    st.write_state(_prev(SLUG, range(1, 101)), tmp_path / "base.npz")
    _listing(tmp_path, range(1, 41))
    (tmp_path / "fetch.json").write_text(json.dumps(_fetch()), encoding="utf-8")
    (tmp_path / "in.json").write_text(text, encoding="utf-8")
    paths = {"--base-state": "base.npz", "--fetch-summary": "fetch.json", "--evidence-in": "in.json",
             "--evidence-out": "out.json", "--out": "links.json"}  # fmt: skip
    args = ["--raw-dir", str(tmp_path)] + [x for k, v in paths.items() for x in (k, str(tmp_path / v))]
    shop = Shop()
    assert de.main(args, get=shop) == 0
    stores, damaged = rule.read_evidence(tmp_path / "out.json")
    assert damaged == [] and len(stores[SLUG]["sample"]["links"]) == len(shop.urls) == 40
    who = rule.EVERY_STORE if not text else SLUG
    assert rule.restarted_in(tmp_path / "out.json") == [who]
    assert f"::warning::drop evidence unreadable, collected again: {who}" in capsys.readouterr().out


def _runs_both(tmp_path: Path, evidence: str, listed: int = 95) -> tuple[int, dict[str, Any]]:
    """The evidence step and then the builder, as in the workflow: rows left, and the new evidence."""
    pytest.importorskip("faiss")
    base = _prev(SLUG, range(1, 101))
    base.store_meta[SLUG] = {"crawl": "partial", "next_page": 1, "handles": {}}
    st.write_state(base, tmp_path / "base.npz")
    _listing(tmp_path, range(1, listed + 1))
    (tmp_path / "fetch.json").write_text(json.dumps(_fetch()), encoding="utf-8")
    (tmp_path / "in.json").write_text(evidence, encoding="utf-8")
    args = ["--raw-dir", str(tmp_path), "--fetch-summary", str(tmp_path / "fetch.json")]
    ev = ["--base-state", str(tmp_path / "base.npz"), "--evidence-in", str(tmp_path / "in.json")]
    ev += ["--evidence-out", str(tmp_path / "e.json"), "--out", str(tmp_path / "links.json")]
    assert de.main([*args, *ev], get=Shop(LIVE)) == 0
    build = ["--state-in", str(tmp_path / "base.npz"), "--state-out", str(tmp_path / "s.npz")]
    build += ["--report-json", str(tmp_path / "r.json"), "--report-md", str(tmp_path / "r.md")]
    assert ib.main([*args, *build, "--evidence", str(tmp_path / "e.json")]) == 0
    kept = st.read_state(tmp_path / "s.npz").store_meta[SLUG]
    assert kept.get("previous_listed") != rule.LOST  # a published state only holds real counts
    return len(st.read_rows_light(tmp_path / "s.npz")), _stores(tmp_path / "e.json")


INTACT = {"version": 1, "stores": {SLUG: {"previous_listed": 200, "sample": None}}}


@pytest.mark.parametrize("text", [json.dumps(INTACT), "", '{"version": 1, "stores": {"libas": {"sample": 3}}}'])
def test_a_lost_count_drops_no_row_that_the_count_would_have_kept(
    tmp_path: Path, text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Last count 200, now 95 of 100 held rows listed. Only that fall keeps the five rows."""
    monkeypatch.setattr(de, "GAP_S", 1e-6)
    rows, _ = _runs_both(tmp_path, text)
    assert rows == 100


def test_a_lost_count_stays_lost_until_nothing_is_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(de, "GAP_S", 1e-6)
    _, stores = _runs_both(tmp_path, "")
    assert stores[SLUG]["previous_listed"] == rule.LOST
    assert stores["tjori"] == {"previous_listed": rule.LOST, "sample": None}  # a store that was not in this run
    assert rule.read_evidence(tmp_path / "e.json")[1] == []
    text = (tmp_path / "e.json").read_text(encoding="utf-8")
    rows, stores = _runs_both(tmp_path, text)  # the next run knows it too
    assert (rows, stores[SLUG]["previous_listed"]) == (100, rule.LOST)
    rows, stores = _runs_both(tmp_path, text, listed=100)
    assert (rows, stores[SLUG]["previous_listed"]) == (100, 100)


def test_the_count_of_a_published_build_replaces_a_lost_one() -> None:
    got = rule.with_counts({}, {"a": {"previous_listed": 40}, "b": {}}, ["a", "b"])
    assert got == {"a": {"previous_listed": 40, "sample": None}, "b": {"previous_listed": rule.LOST, "sample": None}}
    assert rule.next_previous(rule.LOST, 60, executed=True, candidates=5) == 60
    assert rule.next_previous(rule.LOST, 60, executed=False, candidates=5) == rule.LOST
    assert rule.triggers(100, 95, rule.LOST, 5) == ["last_count_lost"]
    assert rule.triggers(100, 100, rule.LOST, 0) == []


def test_the_next_run_does_not_report_the_old_restart_again(tmp_path: Path) -> None:
    rule.write_evidence({"a": {"previous_listed": 1, "sample": None}}, tmp_path / "e.json", ["a"])
    assert rule.read_evidence(tmp_path / "e.json") == ({"a": {"previous_listed": 1, "sample": None}}, [])
    assert rule.restarted_in(tmp_path / "e.json") == ["a"]
    assert rule.restarted_in(tmp_path / "gone.json") == []


def _page(*stock: str) -> rf.HttpResponse:
    offers = [{"@type": "Offer", "availability": f"http://schema.org/{s}"} for s in stock]
    html = f'<script type="application/ld+json">{json.dumps({"offers": offers})}</script>'
    return rf.HttpResponse(200, {}, html)


def test_sold_out_pages_are_not_dead_and_counted_on_their_own(tmp_path: Path) -> None:
    _listing(tmp_path, range(1, 41))
    out, report = _collect(tmp_path, Shop(_page("OutOfStock", "OutOfStock")), _fetch())
    (line,) = report["stores"]
    # section 5.7: the live page of the held product that is sold out is removable, and still counted on its own
    assert (line["verdict"], line["sold_out"], line["statuses"]) == (rule.PASSED, 40, {"removable": 40})
    assert "sold out" in de.to_markdown(report).splitlines()[0]
    rule.write_evidence(out, tmp_path / "e.json")
    assert rule.read_evidence(tmp_path / "e.json") == (out, [])
    _, report = _collect(tmp_path, Shop(), _fetch(), out)  # still known in the next run
    assert report["stores"][0]["sold_out"] == 40
    _, report = _collect(tmp_path, Shop(), _fetch())
    assert report["stores"][0]["sold_out"] == 0


def test_the_count_of_the_published_state_wins() -> None:
    saved = {"a": {"previous_listed": 100, "sample": {"x": 1}}, "b": {"previous_listed": 5, "sample": None}}  # fmt: skip
    got = rule.with_counts(saved, {"a": {"previous_listed": 40}, "b": {}, "c": {"previous_listed": 7}})
    assert got["a"] == {"previous_listed": 40, "sample": {"x": 1}}
    assert got["b"]["previous_listed"] == 5 and got["c"] == {"previous_listed": 7, "sample": None}


def test_the_count_survives_a_published_build(tmp_path: Path) -> None:
    (tmp_path / "catalogue.parquet").write_bytes(b"x")
    meta = {"crawl": "partial", "next_page": 1, "handles": {}, "previous_listed": 40}
    bad = {**meta, "previous_listed": "40"}
    st.write_crawl_state({"a": meta, "b": bad}, tmp_path / "catalogue.parquet", tmp_path / "c.gz")
    owner = st._file_sha256(tmp_path / "catalogue.parquet")  # noqa: SLF001
    assert st.parse_crawl_state((tmp_path / "c.gz").read_bytes(), owner) == ({"a": meta}, ["b"])


@pytest.mark.parametrize(("before", "rows"), [(100, 60), (60, 55)])
def test_the_builder_compares_with_the_count_of_its_base_state(
    tmp_path: Path, before: int, rows: int
) -> None:
    """55 of 60 rows listed: only the fall from 100 listed products keeps the rows."""
    pytest.importorskip("faiss")
    _listing(tmp_path, range(1, 56))
    base = _prev(SLUG, range(1, 61))
    base.store_meta[SLUG] = {"crawl": "partial", "next_page": 1, "handles": {}, "previous_listed": before}
    st.write_state(base, tmp_path / "base.npz")
    (tmp_path / "fetch.json").write_text(json.dumps(_fetch()), encoding="utf-8")
    args = ["--fetch-summary", str(tmp_path / "fetch.json"), "--raw-dir", str(tmp_path)]
    args += ["--state-in", str(tmp_path / "base.npz"), "--state-out", str(tmp_path / "s.npz")]
    args += ["--report-json", str(tmp_path / "r.json"), "--report-md", str(tmp_path / "r.md")]
    assert ib.main([*args, "--embedder", "fake"]) == 0
    assert len(st.read_rows_light(tmp_path / "s.npz")) == rows


def test_the_command_reads_and_writes_the_files(tmp_path: Path) -> None:
    _listing(tmp_path, range(1, 41))
    st.write_state(_prev(SLUG, range(1, 101)), tmp_path / "base.npz")
    (tmp_path / "fetch.json").write_text(json.dumps(_fetch(requests=70)), encoding="utf-8")
    args = ["--base-state", str(tmp_path / "base.npz"), "--raw-dir", str(tmp_path)]
    args += ["--fetch-summary", str(tmp_path / "fetch.json"), "--out", str(tmp_path / "r.json")]
    args += ["--evidence-out", str(tmp_path / "e.json")]
    assert de.main(args, get=Shop()) == 0
    assert _stores(tmp_path / "e.json")[SLUG]["previous_listed"] == 40
    # a broken fetch summary still stops the step: only evidence starts again (section 5.6, answer 3)
    (tmp_path / "fetch.json").write_text("{", encoding="utf-8")
    assert de.main(args, get=Shop()) == 2


@pytest.mark.parametrize("listed", [40, 95])  # with 95 only the lost count speaks against the drop
@pytest.mark.parametrize("text", ["", "{", '{"version": 1, "stores": {"libas": {"sample": 3}}}'])
def test_the_builder_keeps_the_rows_and_raises_the_alert_when_evidence_is_unreadable(
    tmp_path: Path, text: str, listed: int
) -> None:
    pytest.importorskip("faiss")
    _listing(tmp_path, range(1, listed + 1))
    st.write_state(_prev(SLUG, range(1, 101)), tmp_path / "base.npz")
    (tmp_path / "fetch.json").write_text(json.dumps(_fetch()), encoding="utf-8")
    (tmp_path / "e.json").write_text(text, encoding="utf-8")
    args = ["--fetch-summary", str(tmp_path / "fetch.json"), "--raw-dir", str(tmp_path)]
    args += ["--state-in", str(tmp_path / "base.npz"), "--state-out", str(tmp_path / "s.npz")]
    args += ["--report-json", str(tmp_path / "r.json"), "--report-md", str(tmp_path / "r.md")]
    assert ib.main([*args, "--evidence", str(tmp_path / "e.json")]) == 0
    assert len(st.read_rows_light(tmp_path / "s.npz")) == 100  # no evidence: none dropped
    who = SLUG if "libas" in text else rule.EVERY_STORE
    report = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert report["evidence_restarted"] == [who]
    assert f"evidence unreadable, collected again: {who}" in (tmp_path / "r.md").read_text(encoding="utf-8")


def test_the_builder_passes_on_what_the_evidence_step_restarted(tmp_path: Path) -> None:
    pytest.importorskip("faiss")
    _listing(tmp_path, range(1, 101))
    st.write_state(_prev(SLUG, range(1, 101)), tmp_path / "base.npz")
    (tmp_path / "fetch.json").write_text(json.dumps(_fetch()), encoding="utf-8")
    rule.write_evidence({}, tmp_path / "e.json", [SLUG])
    args = ["--fetch-summary", str(tmp_path / "fetch.json"), "--raw-dir", str(tmp_path)]
    args += ["--state-in", str(tmp_path / "base.npz"), "--state-out", str(tmp_path / "s.npz")]
    args += ["--report-json", str(tmp_path / "r.json"), "--report-md", str(tmp_path / "r.md")]
    assert ib.main([*args, "--evidence", str(tmp_path / "e.json")]) == 0
    assert json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["evidence_restarted"] == [SLUG]
