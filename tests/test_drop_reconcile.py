"""scripts/ops/drop_reconcile.py: actual sitemap drops vs the Dec 14 measurement, pre-registered verdict.

Hermetic: synthetic reports and baselines under ``tmp_path``, one end-to-end case through the real
builder (fake embedder), no network.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
sys.path.insert(0, str(Path(__file__).parent))
import drop_reconcile as dr  # noqa: E402
from test_incremental_build import prod  # noqa: E402
from test_incremental_sitemap_drop import CH_OK, _build, _prev  # noqa: E402

from src.refresh import incremental as inc  # noqa: E402
from src.refresh import state as st  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
COMMITTED = REPO / "reports" / "catalogue-refresh" / "sitemap_absent_baseline_2026-12-14.json"


def _baseline(absent: dict[str, int], served: int = 1000) -> dict[str, Any]:
    stores = {
        s: {"served_rows": served, "absent_rows": n, "sitemap_n": 1, "sitemap_complete": True}
        for s, n in absent.items()
    }
    return {
        "stores": stores,
        "totals": {"served_rows": served * len(stores), "absent_rows": sum(absent.values())},
    }


def _rep(slug: str, dropped: int, **kw: Any) -> dict[str, Any]:
    """A build-report store row whose base rows add up (the reconciler checks the identity)."""
    s = inc._empty_store_report(slug, kw.pop("status", "partial"))
    base = kw.pop("state_rows", 10000)
    total = kw.pop("total_dropped", dropped)  # sitemap drops plus any other drop
    s.update(state_rows=base, sitemap_dropped=dropped, dropped=total, sitemap_note="applied")
    s.update(kw)
    if s["carry_reason"]:
        s["carried_over"] = base  # carried whole (the planned drop is discarded)
    else:
        refetched = s["unchanged"] + s["changed"]
        s["retained"] = kw.get("retained", base - s["dropped"] - refetched)
    return s


def _not_attempted(slug: str) -> dict[str, Any]:
    return _rep(
        slug, 0, status="not_attempted", carry_reason="not_attempted", sitemap_note="not_evaluated"
    )


def _report(*stores: dict[str, Any]) -> dict[str, Any]:
    return {"stores": list(stores)}


def _buckets(res: dict[str, Any]) -> dict[str, str]:
    return {s["store"]: s["bucket"] for s in res["stores"]}


def test_committed_baseline_is_the_dec14_measurement() -> None:
    data = json.loads(COMMITTED.read_text(encoding="utf-8"))
    assert data["n_stores"] == len(data["stores"]) == 38
    assert data["totals"] == {"served_rows": 89407, "absent_rows": 16833}
    assert dr.validate_baseline(data) is data["stores"]
    assert data["stores"]["jadeblue"]["absent_rows"] == 4283
    assert "runF" in data["provenance"]


def test_total_within_15_percent_proceeds_and_the_edge_is_inclusive() -> None:
    base = _baseline({"a": 1000, "b": 1000})  # expected 2000; +15% = 2300 exactly
    at_edge = dr.reconcile(_report(_rep("a", 1150), _rep("b", 1150)), base)
    assert at_edge["verdict"] == "PROCEED" and at_edge["deviation"] == 300
    below = dr.reconcile(_report(_rep("a", 850), _rep("b", 850)), base)
    assert below["verdict"] == "PROCEED" and below["deviation"] == -300


def _relisted_a_and_blocked_b() -> tuple[dict, dict, dict, dict]:
    """a: Dec 14 1000 absent, 500 absent now and 500 dropped (relisted since). b: 100 absent on
    Dec 14, carried whole by the shrink guard (planned 90, discarded): rule_block, untested."""
    seed = {"a": [f"a{i}" for i in range(1000)], "b": [f"b{i}" for i in range(100)]}
    sitemap = {"a": frozenset(seed["a"][500:]), "b": frozenset(seed["b"][90:])}
    rep = _report(_rep("a", 500), _rep("b", 90, carry_reason="shrink_guard"))
    return rep, _baseline({"a": 1000, "b": 100}), seed, sitemap


def test_outside_the_band_with_every_store_explained_is_proceed_explained() -> None:
    res = dr.reconcile(*_relisted_a_and_blocked_b())
    assert res["actual_dropped_38"] == 500  # the discarded planned drop is not counted
    assert abs(res["deviation"]) * 100 > 15 * res["expected_dec14_absent"]  # out of band
    assert res["untested_dec14_absent"] == 100  # <= 15% of 1100: a named minority
    assert res["verdict"] == "PROCEED (explained)"
    assert _buckets(res) == {"a": dr.RELISTED, "b": dr.RULE_BLOCK}


def test_outside_the_band_with_an_unexplained_store_holds() -> None:
    base = _baseline({"a": 1000, "b": 1000})
    # applied rule, no sitemap evidence given: the gap to Dec 14 cannot be explained
    res = dr.reconcile(_report(_rep("a", 1000), _rep("b", 100)), base)
    assert res["verdict"] == "HOLD" and res["unexplained_stores"] == ["b"]


@pytest.mark.parametrize(
    ("diff", "carry", "note", "actual", "now", "refetched", "want"),
    [
        (0, "", "applied", 5, 5, 0, dr.MATCH),
        (0, "failed", "not_evaluated", 0, None, 0, dr.MATCH),  # nothing to explain
        (-9, "shrink_guard", "applied", 0, None, 0, dr.RULE_BLOCK),
        (-9, "", "listed_below_floor", 0, None, 0, dr.RULE_BLOCK),
        (-9, "", "no_handle_overlap", 0, None, 0, dr.RULE_BLOCK),
        # sitemap_incomplete, each branch alone: a fetch-failure carry with a note that LOOKS complete
        (-9, "failed", "applied", 0, None, 0, dr.INCOMPLETE),
        (-9, "not_attempted", "listed_below_floor", 0, None, 0, dr.INCOMPLETE),
        # ... and a note that is not complete with no carry reason
        (-9, "", "not_evaluated", 0, None, 0, dr.INCOMPLETE),
        (-9, "", "sitemap_child_failed", 0, None, 0, dr.INCOMPLETE),
        (-9, "", "sitemap_not_complete", 0, None, 0, dr.INCOMPLETE),
        (-9, "", "sitemap_empty", 0, None, 0, dr.INCOMPLETE),
        (-9, "", "no_sitemap", 0, None, 0, dr.INCOMPLETE),
        # an incomplete sitemap beats the shrink guard: nothing was judged, so it is not a "block"
        (-9, "shrink_guard", "sitemap_not_complete", 0, None, 0, dr.INCOMPLETE),
        (-9, "shrink_guard", "no_sitemap", 0, None, 0, dr.INCOMPLETE),
        (-9, "", "applied", 4, 4, 0, dr.RELISTED),
        (-9, "", "applied", 4, 7, 0, dr.UNEXPLAINED),
        (-9, "", "applied", 4, None, 0, dr.UNEXPLAINED),
        (-9, "", "applied", 4, 6, 2, dr.RELISTED),  # 2 of the 6 absent were refetched, not dropped
        (-9, "", "applied", 4, 6, 1, dr.UNEXPLAINED),
    ],
)
def test_bucket_assignment(
    diff: int, carry: str, note: str, actual: int, now: int | None, refetched: int, want: str
) -> None:
    assert dr.classify(diff, carry, note, actual, now, refetched) == want


def test_relisted_bucket_needs_this_runs_sitemap_and_the_seed() -> None:
    base = _baseline({"a": 4})
    seed = {"a": ["h1", "h2", "h3", "h4", "h5", None, "h7"]}  # a row without handle is never absent
    sitemap = {"a": frozenset({"h1", "h2", "h3"})}  # h4, h5, h7 absent now: expected-now 3
    res = dr.reconcile(_report(_rep("a", 3)), base, seed, sitemap)
    row = res["stores"][0]
    assert row["expected_now_absent"] == 3 and row["diff"] == -1
    assert row["bucket"] == dr.RELISTED
    wrong = dr.reconcile(_report(_rep("a", 2)), base, seed, sitemap)
    assert wrong["stores"][0]["bucket"] == dr.UNEXPLAINED


def test_a_renamed_handle_refetched_this_run_is_not_unexplained() -> None:
    """Seed h1,h2,h3; sitemap {h1,h3}; id 2 refetched (never dropped): actual 0 == 1 - 1."""
    base = _baseline({"a": 1})
    seed = {"a": ["h1", "h2", "h3"]}
    sitemap = {"a": frozenset({"h1", "h3"})}
    rep = _report(_rep("a", 0, changed=1, sitemap_absent_refetched=1))
    res = dr.reconcile(rep, base, seed, sitemap)
    row = res["stores"][0]
    assert (row["expected_now_absent"], row["refetched_absent"], row["sitemap_dropped"]) == (
        1,
        1,
        0,
    )
    assert row["bucket"] == dr.RELISTED and res["verdict"] == "PROCEED (explained)"
    # without the refetch count the same numbers are unexplained
    rep2 = _report(_rep("a", 0, changed=1, sitemap_absent_refetched=0))
    assert dr.reconcile(rep2, base, seed, sitemap)["verdict"] == "HOLD"


def test_columns_carried_refetched_new_dropped_other_and_totals() -> None:
    base = _baseline({"a": 10, "b": 10})
    a = _rep("a", 10, unchanged=7, changed=3, new=5, state_rows=1000, total_dropped=14)
    b = _rep("b", 0, carry_reason="failed", state_rows=1000, status="failed")
    res = dr.reconcile(_report(a, b, _rep("zz_other", 0, state_rows=50)), base)
    ra, rb = res["stores"]
    assert (ra["carried"], ra["refetched"], ra["new"], ra["base_rows"]) == (976, 10, 5, 1000)
    assert (ra["sitemap_dropped"], ra["dropped_other"]) == (10, 4)
    assert (rb["carried"], rb["refetched"], rb["sitemap_dropped"], rb["dropped_other"]) == (
        1000,
        0,
        0,
        0,
    )
    assert res["base_rows_all_stores"] == 2050 and res["base_rows_38_stores"] == 2000
    assert res["other_stores_base_rows"] == 50


def test_base_rows_that_do_not_add_up_is_bad_input() -> None:
    base = _baseline({"a": 10})
    broken = _rep("a", 10)
    broken["retained"] -= 1  # one base row unaccounted for
    with pytest.raises(dr.ReconcileInputError, match="base 10000 !="):
        dr.reconcile(_report(broken), base)
    negative = _rep("a", 10)
    negative["dropped"] = 5  # fewer total drops than sitemap drops
    negative["retained"] = 10000 - 5
    with pytest.raises(dr.ReconcileInputError, match="base"):
        dr.reconcile(_report(negative), base)
    # the same check covers a store outside the baseline
    other = _rep("zz", 0)
    other["retained"] -= 1
    with pytest.raises(dr.ReconcileInputError, match="report zz"):
        dr.reconcile(_report(_rep("a", 10), other), base)


def test_a_run_that_judged_no_sitemap_is_inconclusive_not_proceed() -> None:
    """Every store carried as not_attempted: nothing dropped, nothing judged."""
    absent = {f"s{i}": 100 for i in range(10)}
    res = dr.reconcile(_report(*[_not_attempted(s) for s in absent]), _baseline(absent))
    assert res["verdict"] == "INCONCLUSIVE" and res["judged_stores"] == 0
    assert res["actual_dropped_38"] == 0 and len(res["incomplete_stores"]) == 10
    assert res["incomplete_dec14_absent"] == 1000 and res["reasons"]
    assert set(_buckets(res).values()) == {dr.INCOMPLETE}
    # a failed run with zero Dec 14 absent rows is still "nothing judged"
    zero = dr.reconcile(_report(_not_attempted("a")), _baseline({"a": 0}))
    assert zero["verdict"] == "INCONCLUSIVE"


def test_a_run_where_every_store_was_rule_blocked_is_inconclusive_not_proceed() -> None:
    """Round-2 review: judged but blocked stores drop nothing, so they test nothing either."""
    absent = {f"s{i}": 100 for i in range(10)}
    floor = dr.reconcile(
        _report(*[_rep(s, 0, sitemap_note="listed_below_floor") for s in absent]),
        _baseline(absent),
    )
    assert floor["verdict"] == "INCONCLUSIVE" and floor["actual_dropped_38"] == 0
    assert floor["judged_stores"] == 10 and len(floor["untested_stores"]) == 10
    assert set(_buckets(floor).values()) == {dr.RULE_BLOCK}
    guarded = dr.reconcile(
        _report(*[_rep(s, 100, carry_reason="shrink_guard") for s in absent]), _baseline(absent)
    )
    assert guarded["verdict"] == "INCONCLUSIVE" and guarded["untested_dec14_absent"] == 1000


def test_rule_blocked_stores_count_toward_the_15_percent_untested_limit() -> None:
    # expected 2000 -> limit 300; b is judged (complete sitemap) but its drop was refused
    at_limit = dr.reconcile(
        _report(_rep("a", 1700), _rep("b", 0, sitemap_note="listed_below_floor")),
        _baseline({"a": 1700, "b": 300}),
    )
    assert at_limit["untested_dec14_absent"] == 300 and at_limit["verdict"] == "PROCEED"
    over = dr.reconcile(
        _report(_rep("a", 1900), _rep("b", 0, sitemap_note="listed_below_floor")),
        _baseline({"a": 1699, "b": 301}),
    )
    assert over["incomplete_stores"] == []  # every store judged, yet too little was tested
    assert over["verdict"] == "INCONCLUSIVE"


def test_incomplete_stores_limit_is_15_percent_of_the_dec14_figure_inclusive() -> None:
    # expected 2000 -> limit 300 absent rows held by incomplete stores
    at_limit = dr.reconcile(
        _report(_rep("a", 1700), _not_attempted("b")), _baseline({"a": 1700, "b": 300})
    )
    assert at_limit["incomplete_dec14_absent"] == 300
    assert at_limit["verdict"] == "PROCEED"  # a=1700 vs 2000 is -15%: inside the band
    over = dr.reconcile(
        _report(_rep("a", 1699), _not_attempted("b")), _baseline({"a": 1699, "b": 301})
    )
    assert over["verdict"] == "INCONCLUSIVE"
    # the band alone must not pass a mostly incomplete run: total 1900 of 2000 is inside the band
    banded = dr.reconcile(
        _report(_rep("a", 1900), _not_attempted("b")), _baseline({"a": 1699, "b": 301})
    )
    assert abs(banded["deviation"]) * 100 <= 15 * banded["expected_dec14_absent"]
    assert banded["verdict"] == "INCONCLUSIVE"


def test_explained_needs_judged_stores_plus_a_small_incomplete_minority() -> None:
    rep, _, seed, sitemap = _relisted_a_and_blocked_b()
    rep["stores"].append(_not_attempted("c"))
    base = _baseline({"a": 1000, "b": 100, "c": 60})  # expected 1160, untested limit 174
    res = dr.reconcile(rep, base, seed, sitemap)
    assert res["incomplete_stores"] == ["c"] and res["judged_stores"] == 2
    assert res["untested_stores"] == ["b", "c"] and res["untested_dec14_absent"] == 160
    assert _buckets(res) == {"a": dr.RELISTED, "b": dr.RULE_BLOCK, "c": dr.INCOMPLETE}
    assert res["verdict"] == "PROCEED (explained)"


def test_drops_outside_the_baseline_stores_block_a_plain_proceed() -> None:
    base = _baseline({"a": 1000})
    rep = _report(_rep("a", 1000), _rep("zz", 5, sitemap_note="applied"))
    res = dr.reconcile(rep, base)
    assert res["dropped_outside_baseline"] == 5
    assert res["dropped_outside_baseline_stores"] == [{"store": "zz", "sitemap_dropped": 5}]
    assert res["verdict"] == "HOLD" and "outside the baseline" in res["reasons"][0]
    assert "zz=5" in dr.to_markdown(res)
    # a store outside the baseline that was carried whole dropped nothing
    carried = dr.reconcile(
        _report(_rep("a", 1000), _rep("zz", 5, carry_reason="shrink_guard")), base
    )
    assert carried["dropped_outside_baseline"] == 0 and carried["verdict"] == "PROCEED"


def test_bad_input_fails_closed(tmp_path: Path) -> None:
    base = _baseline({"a": 10, "b": 10})
    with pytest.raises(dr.ReconcileInputError, match="missing from the build report"):
        dr.reconcile(_report(_rep("a", 10)), base)
    bad = _baseline({"a": 10})
    bad["totals"]["absent_rows"] = 11
    with pytest.raises(dr.ReconcileInputError, match="baseline totals"):
        dr.reconcile(_report(_rep("a", 10)), bad)
    with pytest.raises(dr.ReconcileInputError, match="no handle file"):
        dr.reconcile(_report(_rep("a", 10)), _baseline({"a": 10}), {"a": ["h"]}, {"a": None})
    with pytest.raises(dr.ReconcileInputError, match="come together"):
        dr.reconcile(_report(_rep("a", 10)), _baseline({"a": 10}), {"a": ["h"]}, None)


def _write(tmp: Path, name: str, obj: Any) -> Path:
    p = tmp / name
    p.write_text(json.dumps(obj), encoding="utf-8")
    return p


def test_cli_without_a_seed_skips_and_exits_0(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [
        "--report", str(tmp_path / "does-not-exist.json"),
        "--baseline", str(tmp_path / "nor-this.json"),
        "--out-json", str(tmp_path / "o.json"),
        "--out-md", str(tmp_path / "o.md"),
    ]  # fmt: skip
    assert dr.main(args) == 0
    assert dr.SKIP_MESSAGE in capsys.readouterr().out
    assert dr.SKIP_MESSAGE in (tmp_path / "o.md").read_text(encoding="utf-8")


def test_cli_missing_report_with_a_seed_exits_2(tmp_path: Path) -> None:
    seed = tmp_path / "seed" / "index-state.npz"
    seed.parent.mkdir()
    st.write_state(_prev("a", range(3)), seed)
    args = [
        "--report", str(tmp_path / "missing.json"),
        "--baseline", str(_write(tmp_path, "b.json", _baseline({"a": 1}))),
        "--seed", str(seed), "--raw-dir", str(tmp_path),
        "--out-json", str(tmp_path / "o.json"),
        "--out-md", str(tmp_path / "o.md"),
    ]  # fmt: skip
    assert dr.main(args) == 2


def test_cli_a_given_seed_that_is_missing_or_without_raw_dir_is_bad_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    common = [
        "--report", str(_write(tmp_path, "r.json", _report(_rep("a", 1)))),
        "--baseline", str(_write(tmp_path, "b.json", _baseline({"a": 1}))),
        "--out-json", str(tmp_path / "o.json"),
        "--out-md", str(tmp_path / "o.md"),
    ]  # fmt: skip
    assert dr.main([*common, "--seed", str(tmp_path / "gone.npz"), "--raw-dir", str(tmp_path)]) == 2
    assert dr.SKIP_MESSAGE not in capsys.readouterr().out  # not a silent skip
    seed = tmp_path / "seed.npz"
    st.write_state(_prev("a", range(3)), seed)
    assert dr.main([*common, "--seed", str(seed)]) == 2  # no --raw-dir: not "all unexplained"


def test_cli_inconclusive_exits_1_and_writes_the_verdict(tmp_path: Path) -> None:
    seed = tmp_path / "seed.npz"
    st.write_state(_prev("a", range(3)), seed)
    rep = _rep("a", 0, state_rows=3, retained=0, carry_reason="not_attempted", sitemap_note="")
    args = [
        "--report", str(_write(tmp_path, "r.json", _report(rep))),
        "--baseline", str(_write(tmp_path, "b.json", _baseline({"a": 1}))),
        "--seed", str(seed), "--raw-dir", str(tmp_path),
        "--out-json", str(tmp_path / "o.json"), "--out-md", str(tmp_path / "o.md"),
    ]  # fmt: skip
    assert dr.main(args) == 1
    assert (
        json.loads((tmp_path / "o.json").read_text(encoding="utf-8"))["verdict"] == "INCONCLUSIVE"
    )
    assert "INCONCLUSIVE" in (tmp_path / "o.md").read_text(encoding="utf-8")


def test_end_to_end_through_the_real_builder(tmp_path: Path) -> None:
    """Seed of 10 rows (h1..h10); the sitemap now lists h1..h8: 2 rows dropped; Dec 14 had 3."""
    prev = _prev("a", range(1, 11))
    seed = tmp_path / "seed" / "index-state.npz"
    seed.parent.mkdir()
    st.write_state(prev, seed)
    handles = frozenset(f"h{n}" for n in range(1, 9))
    feed = inc.FeedStore(
        "a", "partial", incremental=True, sitemap_handles=handles, sitemap_complete=True,
        sitemap_children=CH_OK,
    )  # fmt: skip
    built = _build(feed, prev)
    assert built.report["stores"][0]["sitemap_dropped"] == 2
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "a__sitemap.json.gz").write_bytes(
        gzip.compress(json.dumps({"handles": sorted(handles)}).encode())
    )
    base = _baseline({"a": 3}, served=10)
    out_json, out_md = tmp_path / "o.json", tmp_path / "o.md"
    args = [
        "--report", str(_write(tmp_path, "report.json", built.report)),
        "--baseline", str(_write(tmp_path, "b.json", base)),
        "--seed", str(seed), "--raw-dir", str(raw),
        "--out-json", str(out_json), "--out-md", str(out_md),
    ]  # fmt: skip
    rc = dr.main(args)
    res = json.loads(out_json.read_text(encoding="utf-8"))
    row = res["stores"][0]
    assert (row["base_rows"], row["sitemap_dropped"], row["dec14_absent"]) == (10, 2, 3)
    assert (row["expected_now_absent"], row["diff"], row["bucket"]) == (2, -1, dr.RELISTED)
    assert res["verdict"] == "PROCEED (explained)" and rc == 0  # 2 vs 3 is -33%: outside the band
    assert "PROCEED (explained)" in out_md.read_text(encoding="utf-8")
    # a seed that is not the report's base (9 rows vs 10) is refused
    other = tmp_path / "seed2" / "index-state.npz"
    other.parent.mkdir()
    st.write_state(_prev("a", range(1, 10)), other)
    args[args.index(str(seed))] = str(other)
    assert dr.main(args) == 2


def test_end_to_end_renamed_handle_refetched_this_run(tmp_path: Path) -> None:
    """Seed h1..h10; the sitemap lists all but h2; id 2 is refetched (renamed handle): the builder
    keeps it, and reconcile must not call that difference unexplained."""
    prev = _prev("a", range(1, 11))
    seed = tmp_path / "seed" / "index-state.npz"
    seed.parent.mkdir()
    st.write_state(prev, seed)
    handles = frozenset({"h1", *(f"h{n}" for n in range(3, 11))})
    feed = inc.FeedStore(
        "a", "partial", [prod(2)], incremental=True, sitemap_handles=handles,
        sitemap_complete=True, sitemap_children=CH_OK,
    )  # fmt: skip
    built = _build(feed, prev)
    assert built.report["stores"][0]["sitemap_absent_refetched"] == 1
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "a__sitemap.json.gz").write_bytes(
        gzip.compress(json.dumps({"handles": sorted(handles)}).encode())
    )
    args = [
        "--report", str(_write(tmp_path, "report.json", built.report)),
        "--baseline", str(_write(tmp_path, "b.json", _baseline({"a": 1}, served=10))),
        "--seed", str(seed), "--raw-dir", str(raw),
        "--out-json", str(tmp_path / "o.json"), "--out-md", str(tmp_path / "o.md"),
    ]  # fmt: skip
    assert dr.main(args) == 0
    row = json.loads((tmp_path / "o.json").read_text(encoding="utf-8"))["stores"][0]
    assert (row["expected_now_absent"], row["refetched_absent"], row["sitemap_dropped"]) == (
        1,
        1,
        0,
    )
    assert row["bucket"] == dr.RELISTED
