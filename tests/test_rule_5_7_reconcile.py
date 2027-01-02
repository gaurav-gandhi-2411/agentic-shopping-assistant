"""Section 5.7, points 4 and the last reading: "tested" is counted in rows, and candidates that are kept or not yet
resolved have a bucket of their own. The +-15% band and the order of the verdict rules are unchanged."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
sys.path.insert(0, str(Path(__file__).parent))
import drop_reconcile as dr  # noqa: E402
from test_drop_reconcile import _baseline, _rep, _report  # noqa: E402

REFUSED = "not_corroborated"


def _mixed(slug: str, dropped: int, kept: int, unresolved: int) -> dict[str, Any]:
    """A store whose candidates are resolved row by row: some dropped, some kept, some still waiting."""
    return _rep(slug, dropped, sitemap_note=REFUSED, kept_unlisted=kept, unresolved=unresolved)


def test_a_store_with_a_drop_result_counts_in_full_and_a_mixed_store_by_its_resolved_rows() -> None:
    base = _baseline({"a": 1000, "b": 1000})  # 15% of 2000 = 300 rows may be untested
    res = dr.reconcile(_report(_rep("a", 1000), _mixed("b", 400, 400, 200)), base)
    by = {r["store"]: r for r in res["stores"]}
    assert (by["a"]["untested_rows"], by["b"]["untested_rows"]) == (0, 200)
    assert res["untested_dec14_absent"] == 200 and res["untested_stores"] == ["b"]
    assert res["verdict"] != "INCONCLUSIVE"


def test_untested_rows_above_fifteen_percent_of_the_baseline_are_inconclusive() -> None:
    base = _baseline({"a": 1000, "b": 1000})
    res = dr.reconcile(_report(_rep("a", 1000), _mixed("b", 400, 299, 301)), base)  # 301 of 2000 > 15%
    assert res["verdict"] == "INCONCLUSIVE" and res["untested_dec14_absent"] == 301
    res = dr.reconcile(_report(_rep("a", 1000), _mixed("b", 400, 300, 300)), base)  # exactly 15%
    assert res["verdict"] != "INCONCLUSIVE"


def test_a_store_kept_whole_as_verified_unlisted_counts_as_tested() -> None:
    base = _baseline({"a": 1000, "b": 1000})
    kept = _rep("b", 0, kept_unlisted=1000)  # the sample said KEEP: nothing dropped, nothing waits
    res = dr.reconcile(_report(_rep("a", 1000), kept), base)
    by = {r["store"]: r for r in res["stores"]}
    assert by["b"]["untested_rows"] == 0 and by["b"]["no_result"] is False
    assert res["untested_stores"] == []


def test_a_run_in_which_no_store_has_a_result_is_inconclusive_however_few_rows_wait() -> None:
    base = _baseline({"a": 1000, "b": 1000})
    refused = [_rep(s, 0, sitemap_note=REFUSED, unresolved=5) for s in ("a", "b")]
    assert dr.reconcile(_report(*refused), base)["verdict"] == "INCONCLUSIVE"


def test_a_store_refused_without_saying_which_rows_wait_counts_with_its_baseline() -> None:
    base = _baseline({"a": 1000, "b": 1000})
    res = dr.reconcile(_report(_rep("a", 1000), _rep("b", 0, sitemap_note=REFUSED)), base)
    assert res["untested_dec14_absent"] == 1000 and res["verdict"] == "INCONCLUSIVE"


def test_the_buckets_of_kept_and_unresolved_candidates() -> None:
    # seed rows absent now: 10; 2 renamed or sold out in the feed (no candidates); 3 dropped; 5 waiting
    assert dr.classify(-9, "", REFUSED, 3, 10, 2, unresolved=5, kept=0) == dr.PARTLY
    assert dr.classify(-9, "", REFUSED, 3, 10, 2, unresolved=4, kept=0) == dr.UNEXPLAINED  # a row is missing
    # 6 verified live but unlisted and 2 renamed (8 absent rows that are no candidates), 2 dropped, nothing waits
    assert dr.classify(-9, "", "applied", 2, 10, 8, unresolved=0, kept=6) == dr.KEPT
    assert dr.classify(-9, "", "applied", 2, 10, 2, unresolved=0, kept=6) == dr.UNEXPLAINED
    # nothing dropped, nothing kept: the rule refused, as before
    assert dr.classify(-9, "", REFUSED, 0, 10, 0, unresolved=10, kept=0) == dr.RULE_BLOCK
    assert dr.classify(-9, "shrink_guard", "applied", 0, None, 0) == dr.RULE_BLOCK
    assert dr.classify(0, "", "applied", 5, 5, 0) == dr.MATCH


def test_the_markdown_and_the_band_are_unchanged() -> None:
    base = _baseline({"a": 1000, "b": 1000})
    res = dr.reconcile(_report(_rep("a", 1150), _rep("b", 1150)), base)
    assert res["verdict"] == "PROCEED" and res["tolerance_percent"] == 15
    assert "Drop reconciliation" in dr.to_markdown(res)
