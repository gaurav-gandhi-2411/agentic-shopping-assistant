"""Enumerate the fashion allowlist over a catalogue and build the blind judge samples.

Read-only on the catalogue. Reports (docs/fashion-allowlist.md): every distinct product_type with
counts per store and its resolution, rows excluded per store and per product_type, how many
currently-public rows change eligibility versus the keyword filter it replaces, stores losing more
than 5% of their items. With --samples-dir it also writes the two blind judge samples
(sample_excluded_200.jsonl, sample_eligible_200.jsonl, seed 42) and a separate answer key.

    python scripts/fashion_allowlist_report.py --catalogue <catalogue.parquet> --out-dir <dir> \
        [--samples-dir <dir>]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.catalogue.fashion_allowlist import fashion_verdicts, load_allowlist  # noqa: E402
from src.catalogue.hygiene import _norm, is_non_fashion_item  # noqa: E402
from src.config.store_registry import is_public  # noqa: E402

SEED = 42
SAMPLE_N = 200
TAGS_MAX = 200
LOSS_FLAG_PCT = 5.0


def _pct(a: int, b: int) -> float:
    return 100.0 * a / b if b else 0.0


def build(df: pd.DataFrame) -> pd.DataFrame:
    """Per-row frame: ids, store, type key, new verdict fields and the old keyword verdict."""
    t0 = time.perf_counter()
    verdicts = fashion_verdicts(df)
    t_new = time.perf_counter() - t0
    pts = df["product_type_name"].fillna("").astype(str)
    titles = df["prod_name"].fillna("").astype(str)
    old_nf = [is_non_fashion_item(p, t) for p, t in zip(pts, titles, strict=True)]
    out = pd.DataFrame(
        {
            "article_id": df["article_id"].astype(str).to_numpy(),
            "store": df["store"].fillna("").astype(str).str.lower().to_numpy(),
            "product_type": pts.to_numpy(),
            "title": titles.to_numpy(),
            "type_key": [_norm(p) for p in pts],
            "eligible": [v.eligible for v in verdicts],
            "fashion_class": [v.fashion_class or "" for v in verdicts],
            "source": [v.source for v in verdicts],
            "type_status": [v.type_status for v in verdicts],
            "reason": [v.reason for v in verdicts],
            "old_eligible": [not x for x in old_nf],
        }
    )
    out["public"] = [is_public(s) for s in out["store"]]
    out.attrs["mask_seconds"] = t_new
    return out


def type_table(res: pd.DataFrame) -> list[str]:
    al = load_allowlist()
    lines = [
        "| product_type (normalised) | rows | stores (top 4, rows) | resolution | rows eligible | rows excluded |",
        "|---|---|---|---|---|---|",
    ]
    for key, sub in sorted(res.groupby("type_key"), key=lambda kv: -len(kv[1])):
        stores = ", ".join(f"{s} {n}" for s, n in sub["store"].value_counts().head(4).items())
        if key in al.excluded:
            how = f"EXCLUDED: {al.excluded[key]}"
        elif key in al.type_class:
            how = f"class {al.type_class[key]}"
        elif key in al.generic:
            how = "generic -> tags/title"
        else:
            how = "UNMAPPED -> tags/title"
        el = int(sub["eligible"].sum())
        lines.append(f"| {key or '(empty)'} | {len(sub)} | {stores} | {how} | {el} | {len(sub) - el} |")
    return lines


def store_table(res: pd.DataFrame) -> tuple[list[str], list[str]]:
    lines = [
        "| store | public | rows | eligible under keyword filter | eligible under allowlist | newly excluded | loss % |",
        "|---|---|---|---|---|---|---|",
    ]
    flagged: list[str] = []
    for store, sub in sorted(res.groupby("store"), key=lambda kv: -len(kv[1])):
        old = int(sub["old_eligible"].sum())
        new = int(sub["eligible"].sum())
        newly = int((sub["old_eligible"] & ~sub["eligible"]).sum())
        loss = _pct(newly, old)
        lines.append(
            f"| {store} | {bool(sub['public'].iloc[0])} | {len(sub)} | {old} | {new} | {newly} | {loss:.1f} |"
        )
        if loss > LOSS_FLAG_PCT:
            flagged.append(f"{store}: {newly} of {old} ({loss:.1f}%)")
    return lines, flagged


def write_samples(
    res: pd.DataFrame, out_dir: Path, seed: int = SEED, suffix: str = "", census: bool = False
) -> dict[str, int]:
    """Blind samples (no verdict fields) + one answer key, over public rows only.

    ``suffix`` (e.g. ``_s43``) names a re-draw: sample_<name>_200<suffix>.jsonl and
    answer_key<suffix>.jsonl. When the pool has fewer than SAMPLE_N rows ALL of them are written
    (the seed then only orders them), as docs/fashion-allowlist.md says.

    ``census=True`` (Amendment 2): the excluded side is written WHOLE, in ascending id order, as
    census_excluded.jsonl with only id / store / product_type / title; the eligible side stays a
    seeded sample of SAMPLE_N.
    """
    if res["article_id"].duplicated().any():
        raise SystemExit("article_id is not unique: samples would be ambiguous")
    pools = {
        "excluded": res[res["public"] & res["old_eligible"] & ~res["eligible"]],
        "eligible": res[res["public"] & res["eligible"]],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    key_rows: list[dict[str, object]] = []
    sizes: dict[str, int] = {}
    for name, pool in pools.items():
        ids = sorted(pool["article_id"])
        is_census = census and name == "excluded"
        picked = ids if is_census else random.Random(seed).sample(ids, min(SAMPLE_N, len(ids)))
        sizes[name] = len(picked)
        by_id = pool.set_index("article_id")
        fname = "census_excluded.jsonl" if is_census else f"sample_{name}_200{suffix}.jsonl"
        with (out_dir / fname).open("w", encoding="utf-8") as fh:
            for aid in picked:
                r = by_id.loc[aid]
                rec = {
                    "id": aid,
                    "store": r["store"],
                    "product_type": r["product_type"],
                    "title": r["title"],
                }
                if not is_census:
                    rec["tags"] = ""[:TAGS_MAX]
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                key_rows.append(
                    {
                        "id": aid,
                        "sample": name,
                        "classifier_eligible": bool(r["eligible"]),
                        "fashion_class": r["fashion_class"],
                        "source": r["source"],
                        "reason": r["reason"],
                        "old_keyword_eligible": bool(r["old_eligible"]),
                    }
                )
    with (out_dir / f"answer_key{suffix}.jsonl").open("w", encoding="utf-8") as fh:
        for k in key_rows:
            fh.write(json.dumps(k, ensure_ascii=False) + "\n")
    return sizes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalogue", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--samples-dir", default=None)
    ap.add_argument("--seed", type=int, default=SEED, help="sample seed (re-draw: 43)")
    ap.add_argument("--census", action="store_true", help="write ALL newly excluded rows (gate a)")
    ap.add_argument("--suffix", default="", help="sample file suffix for a re-draw, e.g. _s43")
    ap.add_argument("--md-out", default=None, help="one combined markdown report (committed)")
    args = ap.parse_args()
    df = pd.read_parquet(args.catalogue)
    res = build(df)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    al = load_allowlist()
    pub = res[res["public"]]
    changed = pub[pub["old_eligible"] != pub["eligible"]]
    newly = pub[pub["old_eligible"] & ~pub["eligible"]]
    store_lines, flagged = store_table(res)
    fallback = res[res["type_status"].isin(["generic", "unknown"])]
    fb_types = (
        fallback.groupby("type_key")
        .agg(rows=("eligible", "size"), eligible=("eligible", "sum"))
        .sort_values("rows", ascending=False)
    )
    by_type_excl = res[~res["eligible"]].groupby("type_key").size().sort_values(ascending=False)
    mapping_size = len(al.type_class) + len(al.generic) + len(al.excluded)
    summary = {
        "rows": len(res),
        "public_rows": len(pub),
        "mapping_size": {
            "fashion_types": len(al.type_class),
            "generic_types": len(al.generic),
            "excluded_types": len(al.excluded),
            "total": mapping_size,
        },
        "distinct_catalogue_product_types": int(res["type_key"].nunique()),
        "unmapped_catalogue_types": sorted(
            k
            for k in res["type_key"].unique()
            if k not in al.type_class and k not in al.generic and k not in al.excluded
        ),
        "eligible_allowlist_all": int(res["eligible"].sum()),
        "eligible_keyword_all": int(res["old_eligible"].sum()),
        "excluded_allowlist_all": int((~res["eligible"]).sum()),
        "public_eligible_keyword": int(pub["old_eligible"].sum()),
        "public_eligible_allowlist": int(pub["eligible"].sum()),
        "public_changed_eligibility": len(changed),
        "public_newly_excluded": len(newly),
        "public_newly_included": int((~pub["old_eligible"] & pub["eligible"]).sum()),
        "source_counts_all": dict(Counter(res["source"])),
        "stores_losing_over_5pct": flagged,
        "fallback_types_rows": int(len(fallback)),
        "fallback_types_distinct": int(len(fb_types)),
        "mask_seconds_cold": res.attrs["mask_seconds"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), "utf-8")
    (out / "types.md").write_text("\n".join(type_table(res)) + "\n", "utf-8")
    (out / "stores.md").write_text("\n".join(store_lines) + "\n", "utf-8")
    (out / "fallback_types.md").write_text(fb_types.to_string() + "\n", "utf-8")
    (out / "excluded_by_type.md").write_text(by_type_excl.to_string() + "\n", "utf-8")
    newly_by = newly.groupby(["type_key", "store"]).size().sort_values(ascending=False)
    (out / "newly_excluded_by_type_store.md").write_text(newly_by.to_string() + "\n", "utf-8")
    if args.md_out:
        parts = [
            "# Fashion allowlist: enumeration over the local unified catalogue\n",
            "Generated by `scripts/fashion_allowlist_report.py` (do not edit by hand; regenerate "
            "after any change to `src/catalogue/fashion_allowlist.yaml`). Design and gate: "
            "docs/fashion-allowlist.md. Old = the keyword filter on fix/non-garment-variants (#156).\n",
            "## Summary\n\n```json\n" + json.dumps(summary, indent=1, ensure_ascii=False) + "\n```\n",
            "## Per store\n\n" + "\n".join(store_lines) + "\n",
            "## Product types that needed the tag/title fallback (generic or unmapped)\n\n```\n"
            + fb_types.to_string() + "\n```\n",
            "## Newly excluded public rows by product_type and store\n\n```\n"
            + newly_by.to_string() + "\n```\n",
            "## Every product_type in the catalogue\n\n" + "\n".join(type_table(res)) + "\n",
        ]
        Path(args.md_out).write_text("\n".join(parts), "utf-8")

    # newly excluded titles grouped, for hand reading
    per_type: dict[str, list[str]] = defaultdict(list)
    for r in newly.itertuples():
        per_type[f"{r.store} | {r.type_key}"].append(r.title)
    with (out / "newly_excluded_titles.txt").open("w", encoding="utf-8") as fh:
        for k in sorted(per_type, key=lambda x: -len(per_type[x])):
            fh.write(f"## {k} ({len(per_type[k])})\n")
            for t in sorted(set(per_type[k]))[:25]:
                fh.write(f"  {t}\n")
    if args.samples_dir:
        summary["samples"] = write_samples(
            res, Path(args.samples_dir), args.seed, args.suffix, args.census
        )
        (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), "utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
