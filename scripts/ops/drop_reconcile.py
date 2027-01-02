"""Reconcile this run's sitemap drops with the Dec 14 measurement (report only, never gates publish).

    python -X utf8 -I scripts/ops/drop_reconcile.py --report out/report.json \
        --baseline reports/catalogue-refresh/sitemap_absent_baseline_2026-12-14.json \
        --seed seed/index-state.npz --raw-dir raw \
        --out-json out/drop_reconcile.json --out-md out/drop_reconcile.md

The first master rehearsal (publish=false) starts from the index prod serves today (the seed) and the
large-drop rule removes the base rows whose handle left the store's sitemap. On Dec 14, 16,833 of
the 89,407 served rows of the 38 refreshable stores were absent from their sitemaps
(``sitemap_absent_baseline_2026-12-14.json``). This script compares the two, per store, and prints
the PRE-REGISTERED verdict. A store is JUDGED when a complete sitemap was read and the large-drop rule
ran or refused (build-report ``sitemap_note`` in applied / not_corroborated);
every other store is INCOMPLETE (fetch failed or not attempted, child sitemap failed, empty, none).
Untested is counted in ROWS (rollout doc, section 5.7 point 4). A store that is incomplete or that the
shrink guard carried whole is UNTESTED: its candidates are not known, so its Dec 14 absent rows count. In
every other store the drop candidates still waiting for evidence count (``unresolved`` in the build report); rows
that dropped, were renamed or were verified as live but unlisted are resolved. ``untested_absent`` = the sum. Rules,
in order:

1. ``INCONCLUSIVE``  no store has a result, or ``untested_absent`` > 15% of 16,833 (the run did not
                     exercise the drop on enough of the baseline for any verdict, band included);
2. ``HOLD``          the rule dropped rows from a store outside the 38 baseline stores;
3. ``PROCEED``       total actual drop within +-15% of the Dec 14 figure;
4. ``PROCEED (explained)``  outside that band, but no store is ``unexplained``. Because of rule 1, the
                     explained differences come from tested stores plus at most a named minority of
                     untested stores whose Dec 14 absent rows total <= 15% of 16,833;
5. ``HOLD``          otherwise.

Per store (``diff`` = actual drop - Dec 14 absent rows). Explanation buckets, checked in this order
and only when ``diff != 0`` (``matches_baseline`` otherwise):

1. ``sitemap_incomplete``  no complete sitemap this run (fetch failed, child sitemap failed, empty,
                           none): the rule could not run, nothing was dropped;
2. ``rule_block``          the store was carried whole (shrink guard) or the drop rule refused (a
                           trigger holds and no sample has a result): nothing was dropped or verified;
   ``partly_resolved``     the rule refused a drop of all candidates, but some have a result of their own;
   ``verified_unlisted``   nothing waits any more, and some rows are kept: live, though not listed;
3. ``relisted_or_delisted_since_dec14``  the rule ran and actual == expected now - refetched_absent,
                           where expected now = seed rows absent from THIS run's complete sitemap and
                           refetched_absent = those of them that were no candidates (renamed, or sold out in
                           the feed); the gap to Dec 14 is then
                           the sitemap having moved since then;
4. ``unexplained``         anything else.

"Actual drop" is 0 for a store carried whole: ``sitemap_dropped`` in the build report is the number the
rule PLANNED, which a shrink-guard carry-over then discards. Per store the base rows must satisfy
base = sitemap_dropped + dropped_other + carried + refetched (a partition of the base); a real report
that breaks it is bad input.

Without ``--seed`` (a branch run: nothing is seeded) it prints ``no seed: reconciliation skipped`` and
exits 0. Exit 0 = either PROCEED, 1 = HOLD or INCONCLUSIVE, 2 = bad input (fail closed: missing or
malformed report, baseline totals not adding up, a baseline store missing from the report, the seed
not matching the report's base rows, ``--seed`` given but missing, ``--seed`` without ``--raw-dir``,
a complete sitemap whose handle file is missing, the base-row identity failing).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parents[1])):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from incremental_build import load_sitemap_handles  # noqa: E402

from src.refresh import state as st  # noqa: E402
from src.refresh.delta import canonical_handle  # noqa: E402

TOLERANCE_PERCENT = 15  # pre-registered: +-15% of the Dec 14 figure
SKIP_MESSAGE = "no seed: reconciliation skipped"
# Build-report ``sitemap_note`` values that mean "the whole sitemap was read and judged".
RULE_REFUSED_NOTES = frozenset({"not_corroborated"})
COMPLETE_NOTES = RULE_REFUSED_NOTES | {"applied"}

MATCH = "matches_baseline"
RELISTED = "relisted_or_delisted_since_dec14"
RULE_BLOCK = "rule_block"
PARTLY = "partly_resolved"
KEPT = "verified_unlisted"
INCOMPLETE = "sitemap_incomplete"
UNEXPLAINED = "unexplained"


class ReconcileInputError(Exception):
    """Bad input: the reconciliation cannot be trusted (exit 2)."""


def _int(d: dict[str, Any], key: str, where: str) -> int:
    v = d.get(key)
    if isinstance(v, bool) or not isinstance(v, int):
        raise ReconcileInputError(f"{where}: {key!r} is not an integer ({v!r})")
    return v


def validate_baseline(baseline: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The baseline's per-store table, after checking its totals add up (else ``ReconcileInputError``)."""
    stores = baseline.get("stores")
    totals = baseline.get("totals")
    if not isinstance(stores, dict) or not stores or not isinstance(totals, dict):
        raise ReconcileInputError("baseline has no stores/totals")
    for slug, s in stores.items():
        _int(s, "served_rows", f"baseline {slug}")
        _int(s, "absent_rows", f"baseline {slug}")
    for key in ("served_rows", "absent_rows"):
        total = sum(s[key] for s in stores.values())
        if total != _int(totals, key, "baseline totals"):
            raise ReconcileInputError(
                f"baseline totals {key}={totals[key]} != sum of stores {total}"
            )
    return stores  # type: ignore[no-any-return]


def _by_slug(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = report.get("stores")
    if not isinstance(rows, list) or not rows:
        raise ReconcileInputError("build report has no stores list")
    out: dict[str, dict[str, Any]] = {}
    for s in rows:
        if not isinstance(s, dict) or not isinstance(s.get("slug"), str):
            raise ReconcileInputError("build report store without a slug")
        out[s["slug"]] = s
    return out


def classify(
    diff: int,
    carry_reason: str,
    note: str,
    actual: int,
    expected_now: int | None,
    refetched_absent: int = 0,
    unresolved: int = 0,
    kept: int = 0,
) -> str:
    """Explanation bucket of one store (see the module docstring for the order)."""
    if diff == 0:
        return MATCH
    if (carry_reason and carry_reason != "shrink_guard") or note not in COMPLETE_NOTES:
        return INCOMPLETE  # fetch failed / not attempted / no complete sitemap: nothing was judged
    if carry_reason == "shrink_guard":
        return RULE_BLOCK
    adds_up = expected_now is not None and actual + unresolved == expected_now - refetched_absent
    if note in RULE_REFUSED_NOTES:
        if not actual and not kept:
            return RULE_BLOCK
        return PARTLY if adds_up else UNEXPLAINED
    if adds_up:
        return KEPT if kept else RELISTED
    return UNEXPLAINED


def absent_now(seed_handles: list[str | None], sitemap: frozenset[str]) -> int:
    """Seed rows whose handle the sitemap does not list, compared the way the builder does."""
    listed = {canonical_handle(h) for h in sitemap}
    return sum(1 for h in seed_handles if h and canonical_handle(h) not in listed)


def reconcile(
    report: dict[str, Any],
    baseline: dict[str, Any],
    seed_handles: dict[str, list[str | None]] | None = None,
    sitemaps: dict[str, frozenset[str] | None] | None = None,
) -> dict[str, Any]:
    """The per-store table, totals and verdict.

    ``seed_handles``: store -> the seed rows' ``pdp_handle`` values (None for a row without one);
    ``sitemaps``: store -> this run's complete sitemap handles (None: not available). Both are only
    needed for "expected now", and must come together.
    """
    if (seed_handles is None) != (sitemaps is None):
        raise ReconcileInputError("the seed handles and this run's sitemap files come together")
    base_stores = validate_baseline(baseline)
    rep = _by_slug(report)
    missing = sorted(set(base_stores) - set(rep))
    if missing:
        raise ReconcileInputError(f"stores missing from the build report: {', '.join(missing)}")
    parts = {slug: _split(s) for slug, s in rep.items()}  # also checks the base-row identity
    rows: list[dict[str, Any]] = []
    for slug in sorted(base_stores):
        s, b, p = rep[slug], base_stores[slug], parts[slug]
        where = f"report {slug}"
        carry, note, actual = p["carry"], p["note"], p["sitemap_dropped"]
        expected_now: int | None = None
        refetched_absent = 0
        if note in COMPLETE_NOTES and seed_handles is not None and sitemaps is not None:
            sm = sitemaps.get(slug)
            if sm is None:
                raise ReconcileInputError(f"{slug}: complete sitemap but no handle file")
            expected_now = absent_now(seed_handles.get(slug, []), sm)
            refetched_absent = _int(s, "sitemap_absent_refetched", where)
        diff = actual - b["absent_rows"]
        unresolved, kept = _int(s, "unresolved", where), _int(s, "kept_unlisted", where)
        # Nothing is known about the candidates of a store that is incomplete or carried whole, or whose report
        # says "refused" without saying which rows wait (a report written before section 5.7): its baseline counts.
        whole = note not in COMPLETE_NOTES or bool(carry) or (note in RULE_REFUSED_NOTES and not unresolved)
        rows.append(
            {
                "store": slug,
                "base_rows": p["base"],
                "sitemap_dropped": actual,
                "sitemap_dropped_planned": _int(s, "sitemap_dropped", where),
                "dropped_other": p["dropped_other"],
                "carried": p["carried"],
                "refetched": p["refetched"],
                "new": _int(s, "new", where),
                "dec14_served_rows": b["served_rows"],
                "dec14_absent": b["absent_rows"],
                "expected_now_absent": expected_now,
                "refetched_absent": refetched_absent,
                "diff": diff,
                "bucket": classify(
                    diff, carry, note, actual, expected_now, refetched_absent, unresolved, kept
                ),
                "kept_unlisted": kept,
                "untested_rows": b["absent_rows"] if whole else unresolved,
                "no_result": whole or (note in RULE_REFUSED_NOTES and not actual and not kept),
                "judged": note in COMPLETE_NOTES,
                "sitemap_note": note,
                "carry_reason": carry,
            }
        )
    base_all = sum(p["base"] for p in parts.values())
    base_38 = sum(r["base_rows"] for r in rows)
    expected = sum(b["absent_rows"] for b in base_stores.values())
    actual_total = sum(r["sitemap_dropped"] for r in rows)
    deviation = actual_total - expected
    within = abs(deviation) * 100 <= TOLERANCE_PERCENT * expected
    unexplained = [r["store"] for r in rows if r["bucket"] == UNEXPLAINED]
    incomplete = [r["store"] for r in rows if not r["judged"]]
    incomplete_absent = sum(r["dec14_absent"] for r in rows if not r["judged"])
    # Counted in rows (section 5.7 point 4). A run in which no store has any result tested nothing, however few
    # rows wait (round-2 review: it otherwise read "PROCEED (explained)" with 0 rows dropped).
    untested = [r["store"] for r in rows if r["untested_rows"]]
    untested_absent = sum(r["untested_rows"] for r in rows)
    outside = [
        {"store": slug, "sitemap_dropped": p["sitemap_dropped"]}
        for slug, p in sorted(parts.items())
        if slug not in base_stores and p["sitemap_dropped"]
    ]
    outside_total = sum(o["sitemap_dropped"] for o in outside)
    reasons: list[str] = []
    without = sum(r["no_result"] for r in rows)
    if without == len(rows) or untested_absent * 100 > TOLERANCE_PERCENT * expected:
        verdict = "INCONCLUSIVE"
        reasons.append(
            f"{len(rows) - without} of {len(rows)} stores have a result; {untested_absent} rows are untested "
            f"(waiting for evidence, or in a store without a result), against {expected} Dec 14 absent "
            f"rows (limit {TOLERANCE_PERCENT}%)"
        )
    elif outside_total:
        verdict = "HOLD"
        reasons.append(f"{outside_total} rows dropped outside the baseline stores")
    elif within:
        verdict = "PROCEED"
    elif not unexplained:
        verdict = "PROCEED (explained)"
    else:
        verdict = "HOLD"
        reasons.append(f"unexplained: {', '.join(unexplained)}")
    return {
        "verdict": verdict,
        "reasons": reasons,
        "expected_dec14_absent": expected,
        "actual_dropped_38": actual_total,
        "deviation": deviation,
        "deviation_percent": round(100 * deviation / expected, 2) if expected else None,
        "tolerance_percent": TOLERANCE_PERCENT,
        "unexplained_stores": unexplained,
        "judged_stores": len(rows) - len(incomplete),
        "incomplete_stores": incomplete,
        "incomplete_dec14_absent": incomplete_absent,
        "untested_stores": untested,
        "untested_dec14_absent": untested_absent,
        "dropped_outside_baseline": outside_total,
        "dropped_outside_baseline_stores": outside,
        "base_rows_all_stores": base_all,
        "base_rows_38_stores": base_38,
        "dec14_served_rows_38": sum(b["served_rows"] for b in base_stores.values()),
        "other_stores_base_rows": base_all - base_38,
        "stores": rows,
    }


def _split(s: dict[str, Any]) -> dict[str, Any]:
    """Carry-adjusted partition of one report store's base rows; raises when it does not add up.

    A store carried whole keeps its base as ``carried`` and drops nothing (its reported
    ``sitemap_dropped`` was only planned). Otherwise base = sitemap_dropped + dropped_other
    (``dropped`` - ``sitemap_dropped``) + retained + unchanged + changed.
    """
    where = f"report {s['slug']}"
    carry = str(s.get("carry_reason") or "")
    base = _int(s, "state_rows", where)
    planned = _int(s, "sitemap_dropped", where)
    refetched = _int(s, "unchanged", where) + _int(s, "changed", where)
    if carry:
        out = {"sitemap_dropped": 0, "dropped_other": 0, "carried": _int(s, "carried_over", where)}
        refetched = 0  # a carried store keeps its base whole whatever else the report counted
    else:
        out = {
            "sitemap_dropped": planned,
            "dropped_other": _int(s, "dropped", where) - planned,
            "carried": _int(s, "retained", where),
        }
    total = out["sitemap_dropped"] + out["dropped_other"] + out["carried"] + refetched
    if out["dropped_other"] < 0 or total != base:
        raise ReconcileInputError(
            f"{where}: base {base} != sitemap_dropped {out['sitemap_dropped']} + dropped_other "
            f"{out['dropped_other']} + carried {out['carried']} + refetched {refetched}"
        )
    return {
        **out,
        "carry": carry,
        "note": str(s.get("sitemap_note") or ""),
        "base": base,
        "refetched": refetched,
    }


def to_markdown(result: dict[str, Any], seed_source: dict[str, Any] | None = None) -> str:
    """Step-summary markdown: verdict line first, totals, then the per-store table."""
    r = result
    lines = [
        "## Drop reconciliation (Dec 14 baseline)",
        "",
        f"**Verdict: {r['verdict']}** - actual {r['actual_dropped_38']} vs Dec 14 expected "
        f"{r['expected_dec14_absent']} ({r['deviation']:+d}, {r['deviation_percent']}%; "
        f"band +-{r['tolerance_percent']}%)",
        "",
        f"- base rows, all stores: {r['base_rows_all_stores']}; the 38 refreshable stores: "
        f"{r['base_rows_38_stores']} (Dec 14 served: {r['dec14_served_rows_38']}); "
        f"other stores carried untouched: {r['other_stores_base_rows']}",
    ]
    n = len(r["stores"])
    lines.append(
        f"- stores judged: {r['judged_stores']} of {n}; incomplete: {len(r['incomplete_stores'])} "
        f"({', '.join(r['incomplete_stores']) or 'none'}), holding {r['incomplete_dec14_absent']} "
        "Dec 14 absent rows"
    )
    lines.append(
        f"- stores untested (incomplete or rule-blocked): {len(r['untested_stores'])} "
        f"({', '.join(r['untested_stores']) or 'none'}), holding {r['untested_dec14_absent']} "
        "Dec 14 absent rows (INCONCLUSIVE above 15% of the Dec 14 figure)"
    )
    lines.append(
        f"- dropped outside the baseline stores: {r['dropped_outside_baseline']} "
        + (
            "("
            + ", ".join(
                f"{o['store']}={o['sitemap_dropped']}" for o in r["dropped_outside_baseline_stores"]
            )
            + ")"
            if r["dropped_outside_baseline_stores"]
            else ""
        )
    )
    lines += [f"- reason: {x}" for x in r["reasons"]]
    if seed_source:
        lines.append(f"- seed source: {seed_source.get('source')}")
    if r["unexplained_stores"]:
        lines.append(f"- unexplained: {', '.join(r['unexplained_stores'])}")
    lines += [
        "",
        "| store | base | sitemap_dropped | dropped_other | carried | refetched | new | "
        "Dec14 absent | expected now | refetched_absent | diff | bucket |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in r["stores"]:
        now = "n/a" if s["expected_now_absent"] is None else s["expected_now_absent"]
        lines.append(
            f"| {s['store']} | {s['base_rows']} | {s['sitemap_dropped']} | {s['dropped_other']} | "
            f"{s['carried']} | {s['refetched']} | {s['new']} | {s['dec14_absent']} | {now} | "
            f"{s['refetched_absent']} | {s['diff']:+d} | {s['bucket']} |"
        )
    return "\n".join(lines) + "\n"


def _load_json(path: Path, what: str) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReconcileInputError(f"cannot read {what} {path}: {str(exc)[:160]}") from exc
    if not isinstance(data, dict):
        raise ReconcileInputError(f"{what} {path} is not a JSON object")
    return data


def _seed_handles(seed: Path) -> dict[str, list[str | None]]:
    try:
        rows = st.read_rows_light(seed)
    except st.StateError as exc:
        raise ReconcileInputError(f"cannot read seed state: {str(exc)[:160]}") from exc
    out: dict[str, list[str | None]] = {}
    for store, _aid, _h, row in rows:
        h = row.get("pdp_handle")
        out.setdefault(store, []).append(h if isinstance(h, str) and h else None)
    return out


def main(argv: list[str] | None = None) -> int:
    """CLI entry. 0 = PROCEED (or skipped), 1 = HOLD, 2 = bad input."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--report", required=True, type=Path, help="out/report.json of the build")
    ap.add_argument("--baseline", required=True, type=Path)
    ap.add_argument(
        "--seed", type=Path, default=None, help="the seed index-state.npz (master runs)"
    )
    ap.add_argument("--raw-dir", type=Path, default=None, help="holds {slug}__sitemap.json.gz")
    ap.add_argument("--out-json", required=True, type=Path)
    ap.add_argument("--out-md", required=True, type=Path)
    a = ap.parse_args(argv)
    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_md.parent.mkdir(parents=True, exist_ok=True)
    if a.seed is None:
        print(SKIP_MESSAGE)
        a.out_json.write_text(json.dumps({"skipped": SKIP_MESSAGE}) + "\n", encoding="utf-8")
        a.out_md.write_text(f"## Drop reconciliation\n\n{SKIP_MESSAGE}\n", encoding="utf-8")
        return 0
    if not a.seed.is_file():
        print(f"bad input: --seed {a.seed} is not a file", file=sys.stderr)
        return 2
    if a.raw_dir is None:
        print("bad input: --seed needs --raw-dir (this run's sitemap files)", file=sys.stderr)
        return 2
    try:
        report = _load_json(a.report, "build report")
        baseline = _load_json(a.baseline, "baseline")
        handles = _seed_handles(a.seed)
        rep = _by_slug(report)
        for slug, hs in handles.items():
            have = _int(rep[slug], "state_rows", f"report {slug}") if slug in rep else None
            if have != len(hs):
                raise ReconcileInputError(
                    f"seed has {len(hs)} rows for {slug} but the report's base has {have}"
                )
        extra = sorted(set(rep) - set(handles))
        if any(_int(rep[s], "state_rows", f"report {s}") for s in extra):
            raise ReconcileInputError("the report has base rows for stores the seed lacks")
        sitemaps = {
            slug: load_sitemap_handles(a.raw_dir, slug) for slug in validate_baseline(baseline)
        }
        result = reconcile(report, baseline, handles, sitemaps)
    except ReconcileInputError as exc:
        print(f"bad input: {exc}", file=sys.stderr)
        return 2
    seed_source: dict[str, Any] | None = None
    src_file = a.seed.parent / "seed_source.json"
    if src_file.is_file():
        seed_source = _load_json(src_file, "seed source")
        result["seed_source"] = seed_source
    a.out_json.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    md = to_markdown(result, seed_source)
    a.out_md.write_text(md, encoding="utf-8")
    print(md)
    return 1 if result["verdict"] in ("HOLD", "INCONCLUSIVE") else 0


if __name__ == "__main__":
    raise SystemExit(main())
