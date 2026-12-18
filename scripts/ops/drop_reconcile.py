"""Reconcile this run's sitemap drops with the Dec 14 measurement (report only, never gates publish).

    python -X utf8 -I scripts/ops/drop_reconcile.py --report out/report.json \
        --baseline reports/catalogue-refresh/sitemap_absent_baseline_2026-12-14.json \
        --seed seed/index-state.npz --raw-dir raw \
        --out-json out/drop_reconcile.json --out-md out/drop_reconcile.md

The first master rehearsal (publish=false) starts from the index prod serves today (the seed) and the
large-drop rule removes the base rows whose handle left the store's sitemap. On Dec 14, 16,833 of
the 89,407 served rows of the 38 refreshable stores were absent from their sitemaps
(``sitemap_absent_baseline_2026-12-14.json``). This script compares the two, per store, and prints
the PRE-REGISTERED verdict:

* ``PROCEED``              total actual drop within +-15% of the Dec 14 figure;
* ``PROCEED (explained)``  outside that band, but every store's difference sits in a bucket other than
                           ``unexplained``;
* ``HOLD``                 otherwise.

Per store (``diff`` = actual drop - Dec 14 absent rows). Explanation buckets, checked in this order
and only when ``diff != 0`` (``matches_baseline`` otherwise):

1. ``sitemap_incomplete``  no complete sitemap this run (fetch failed, child sitemap failed, empty,
                           none): the rule could not run, nothing was dropped;
2. ``rule_block``          the store was carried whole (shrink guard) or the large-drop rule refused
                           (listed below the 80% floor / no handle overlap): nothing was dropped;
3. ``relisted_or_delisted_since_dec14``  the rule ran and the actual drop equals the number of seed
                           rows absent from THIS run's complete sitemap ("expected now"), so the gap
                           to Dec 14 is the sitemap having moved since then;
4. ``unexplained``         anything else (also: the rule ran but no sitemap file was given to compute
                           "expected now").

"Actual drop" is 0 for a store carried whole: ``sitemap_dropped`` in the build report is the number the
rule PLANNED, which a shrink-guard carry-over then discards.

Without ``--seed`` (a branch run: nothing is seeded) it prints ``no seed: reconciliation skipped`` and
exits 0. Exit 0 = either PROCEED, 1 = HOLD, 2 = bad input (fail closed: missing or malformed report,
baseline totals not adding up, a baseline store missing from the report, the seed not matching the
report's base rows, a complete sitemap whose handle file is missing).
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

TOLERANCE_PERCENT = 15  # pre-registered: +-15% of the Dec 14 figure
SKIP_MESSAGE = "no seed: reconciliation skipped"
# Build-report ``sitemap_note`` values that mean "the whole sitemap was read and judged".
COMPLETE_NOTES = frozenset({"applied", "listed_below_floor", "no_handle_overlap"})
RULE_REFUSED_NOTES = frozenset({"listed_below_floor", "no_handle_overlap"})

MATCH = "matches_baseline"
RELISTED = "relisted_or_delisted_since_dec14"
RULE_BLOCK = "rule_block"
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


def classify(diff: int, carry_reason: str, note: str, actual: int, expected_now: int | None) -> str:
    """Explanation bucket of one store (see the module docstring for the order)."""
    if diff == 0:
        return MATCH
    if carry_reason and carry_reason != "shrink_guard":
        return INCOMPLETE  # fetch failed / not attempted: no sitemap was judged
    if carry_reason == "shrink_guard" or note in RULE_REFUSED_NOTES:
        return RULE_BLOCK
    if note not in COMPLETE_NOTES:
        return INCOMPLETE
    if expected_now is not None and actual == expected_now:
        return RELISTED
    return UNEXPLAINED


def reconcile(
    report: dict[str, Any],
    baseline: dict[str, Any],
    seed_handles: dict[str, list[str | None]] | None = None,
    sitemaps: dict[str, frozenset[str] | None] | None = None,
) -> dict[str, Any]:
    """The per-store table, totals and verdict.

    ``seed_handles``: store -> the seed rows' ``pdp_handle`` values (None for a row without one);
    ``sitemaps``: store -> this run's complete sitemap handles (None: not available). Both are only
    needed for "expected now".
    """
    base_stores = validate_baseline(baseline)
    rep = _by_slug(report)
    missing = sorted(set(base_stores) - set(rep))
    if missing:
        raise ReconcileInputError(f"stores missing from the build report: {', '.join(missing)}")
    rows: list[dict[str, Any]] = []
    for slug in sorted(base_stores):
        s, b = rep[slug], base_stores[slug]
        where = f"report {slug}"
        carry = str(s.get("carry_reason") or "")
        note = str(s.get("sitemap_note") or "")
        carried_whole = _int(s, "carried_over", where) if carry else 0
        planned = _int(s, "sitemap_dropped", where)
        actual = 0 if carry else planned  # a carry-over discards the planned drop
        expected_now: int | None = None
        if note in COMPLETE_NOTES and seed_handles is not None and sitemaps is not None:
            sm = sitemaps.get(slug)
            if sm is None:
                raise ReconcileInputError(f"{slug}: complete sitemap but no handle file")
            expected_now = sum(1 for h in seed_handles.get(slug, []) if h and h not in sm)
        diff = actual - b["absent_rows"]
        rows.append(
            {
                "store": slug,
                "base_rows": _int(s, "state_rows", where),
                "sitemap_dropped": actual,
                "sitemap_dropped_planned": planned,
                "carried": carried_whole if carry else _int(s, "retained", where),
                "refetched": _int(s, "unchanged", where) + _int(s, "changed", where),
                "new": _int(s, "new", where),
                "dec14_served_rows": b["served_rows"],
                "dec14_absent": b["absent_rows"],
                "expected_now_absent": expected_now,
                "diff": diff,
                "bucket": classify(diff, carry, note, actual, expected_now),
                "sitemap_note": note,
                "carry_reason": carry,
            }
        )
    base_all = 0
    for s in rep.values():
        base_all += _int(s, "state_rows", f"report {s['slug']}")
    base_38 = sum(r["base_rows"] for r in rows)
    expected = sum(b["absent_rows"] for b in base_stores.values())
    actual_total = sum(r["sitemap_dropped"] for r in rows)
    deviation = actual_total - expected
    within = abs(deviation) * 100 <= TOLERANCE_PERCENT * expected
    unexplained = [r["store"] for r in rows if r["bucket"] == UNEXPLAINED]
    if within:
        verdict = "PROCEED"
    elif not unexplained:
        verdict = "PROCEED (explained)"
    else:
        verdict = "HOLD"
    return {
        "verdict": verdict,
        "expected_dec14_absent": expected,
        "actual_dropped_38": actual_total,
        "deviation": deviation,
        "deviation_percent": round(100 * deviation / expected, 2) if expected else None,
        "tolerance_percent": TOLERANCE_PERCENT,
        "unexplained_stores": unexplained,
        "base_rows_all_stores": base_all,
        "base_rows_38_stores": base_38,
        "dec14_served_rows_38": sum(b["served_rows"] for b in base_stores.values()),
        "other_stores_base_rows": base_all - base_38,
        "stores": rows,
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
    if seed_source:
        lines.append(f"- seed source: {seed_source.get('source')}")
    if r["unexplained_stores"]:
        lines.append(f"- unexplained: {', '.join(r['unexplained_stores'])}")
    lines += [
        "",
        "| store | base | sitemap_dropped | carried | refetched | new | Dec14 absent | "
        "expected now | diff | bucket |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in r["stores"]:
        now = "n/a" if s["expected_now_absent"] is None else s["expected_now_absent"]
        lines.append(
            f"| {s['store']} | {s['base_rows']} | {s['sitemap_dropped']} | {s['carried']} | "
            f"{s['refetched']} | {s['new']} | {s['dec14_absent']} | {now} | {s['diff']:+d} | "
            f"{s['bucket']} |"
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
    if a.seed is None or not a.seed.is_file():
        print(SKIP_MESSAGE)
        a.out_json.write_text(json.dumps({"skipped": SKIP_MESSAGE}) + "\n", encoding="utf-8")
        a.out_md.write_text(f"## Drop reconciliation\n\n{SKIP_MESSAGE}\n", encoding="utf-8")
        return 0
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
        sitemaps = (
            {slug: load_sitemap_handles(a.raw_dir, slug) for slug in validate_baseline(baseline)}
            if a.raw_dir is not None
            else None
        )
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
    return 1 if result["verdict"] == "HOLD" else 0


if __name__ == "__main__":
    raise SystemExit(main())
