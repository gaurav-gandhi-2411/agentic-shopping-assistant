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
    s = inc._empty_store_report(slug, kw.pop("status", "partial"))
    s.update(
        state_rows=1000, sitemap_dropped=dropped, sitemap_note="applied", retained=1000 - dropped
    )
    s.update(kw)
    return s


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


def test_outside_the_band_with_every_store_explained_is_proceed_explained() -> None:
    base = _baseline({"a": 1000, "b": 1000})
    # b is carried whole by the shrink guard (planned 900, discarded): rule_block; a matches.
    rep = _report(
        _rep("a", 1000),
        _rep("b", 900, carry_reason="shrink_guard", carried_over=1000, retained=100),
    )
    res = dr.reconcile(rep, base)
    assert res["actual_dropped_38"] == 1000  # the discarded planned drop is not counted
    assert res["verdict"] == "PROCEED (explained)"
    assert _buckets(res) == {"a": dr.MATCH, "b": dr.RULE_BLOCK}


def test_outside_the_band_with_an_unexplained_store_holds() -> None:
    base = _baseline({"a": 1000, "b": 1000})
    # applied rule, no sitemap evidence given: the gap to Dec 14 cannot be explained
    res = dr.reconcile(_report(_rep("a", 1000), _rep("b", 100)), base)
    assert res["verdict"] == "HOLD" and res["unexplained_stores"] == ["b"]


@pytest.mark.parametrize(
    ("diff", "carry", "note", "actual", "now", "want"),
    [
        (0, "", "applied", 5, 5, dr.MATCH),
        (-9, "shrink_guard", "applied", 0, None, dr.RULE_BLOCK),
        (-9, "", "listed_below_floor", 0, None, dr.RULE_BLOCK),
        (-9, "", "no_handle_overlap", 0, None, dr.RULE_BLOCK),
        (-9, "failed", "not_evaluated", 0, None, dr.INCOMPLETE),
        (-9, "", "sitemap_child_failed", 0, None, dr.INCOMPLETE),
        (-9, "", "sitemap_not_complete", 0, None, dr.INCOMPLETE),
        (-9, "", "no_sitemap", 0, None, dr.INCOMPLETE),
        (-9, "", "applied", 4, 4, dr.RELISTED),
        (-9, "", "applied", 4, 7, dr.UNEXPLAINED),
        (-9, "", "applied", 4, None, dr.UNEXPLAINED),
    ],
)
def test_bucket_assignment(
    diff: int, carry: str, note: str, actual: int, now: int | None, want: str
) -> None:
    assert dr.classify(diff, carry, note, actual, now) == want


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


def test_columns_carried_refetched_new_and_totals() -> None:
    base = _baseline({"a": 10, "b": 10})
    a = _rep("a", 10, unchanged=7, changed=3, new=5, retained=980, state_rows=1000)
    b = _rep("b", 0, carry_reason="failed", carried_over=1000, state_rows=1000, status="failed")
    res = dr.reconcile(_report(a, b, _rep("zz_other", 0, state_rows=50)), base)
    ra, rb = res["stores"]
    assert (ra["carried"], ra["refetched"], ra["new"], ra["base_rows"]) == (980, 10, 5, 1000)
    assert (rb["carried"], rb["refetched"], rb["sitemap_dropped"]) == (1000, 0, 0)
    assert res["base_rows_all_stores"] == 2050 and res["base_rows_38_stores"] == 2000
    assert res["other_stores_base_rows"] == 50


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
        "--seed", str(seed),
        "--out-json", str(tmp_path / "o.json"),
        "--out-md", str(tmp_path / "o.md"),
    ]  # fmt: skip
    assert dr.main(args) == 2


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
