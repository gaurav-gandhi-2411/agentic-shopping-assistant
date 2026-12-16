"""Offline comparison of a dry-run index state with the served catalogue (no network).

    python scripts/ops/compare_served_vs_state.py --catalogue <catalogue.parquet> \
        --state run_a/index-state.npz --state run_b/index-state.npz --out reports/6e-dry-run/comparison.md

``--state`` may repeat; for each store the LATEST state whose store crawl is ``complete`` wins, else
the latest state that has rows for it (and the store is flagged as not complete: its ``gone`` count
is then an artefact of the unfinished crawl, not evidence of removals).

Join key: ``article_id`` (the Shopify product id as a string) in both the served ``catalogue.parquet``
and the state rows; ``pdp_handle`` (the product handle) is the cross-check. The served set is
restricted to ``public_stores()`` exactly like the service (src/retrieval/hybrid_search.py).
Samples (seed 42) print title and URL PATH only; no image and no full URL.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config.store_registry import public_stores  # noqa: E402
from src.refresh import state as st  # noqa: E402

SEED = 42
SAMPLE = 30


def pick_states(paths: list[Path]) -> dict[str, tuple[Path, str]]:
    """slug -> (state path, crawl) choosing the latest complete state per store, else the latest."""
    chosen: dict[str, tuple[Path, str]] = {}
    for p in paths:
        meta = st.read_store_meta(p)
        with np.load(p, allow_pickle=False) as z:
            have = set(str(s) for s in np.unique(z["store"]))
        for slug in have:
            crawl = str((meta.get(slug) or {}).get("crawl", "unknown"))
            if slug not in chosen or crawl == "complete" or chosen[slug][1] != "complete":
                chosen[slug] = (p, crawl)
    return chosen


def compare(catalogue: Path, states: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Per-store table plus the gone and new frames (complete stores only) and meta numbers."""
    served = pd.read_parquet(catalogue, columns=["article_id", "prod_name", "pdp_handle", "price_inr", "store"])
    served = served[served["store"].fillna("").astype(str).str.lower().isin(public_stores())].copy()
    served["article_id"] = served["article_id"].astype(str)
    chosen = pick_states(states)
    rows_by_store: dict[str, dict[str, st.StateRow]] = {}
    handles: dict[str, dict] = {}
    cache: dict[Path, st.IndexState] = {}
    for slug, (path, _crawl) in chosen.items():
        if path not in cache:
            cache[path] = st.read_state(path)
        s = cache[path]
        rows_by_store[slug] = {r.article_id: r for r in s.rows if r.store == slug}
        handles[slug] = (s.store_meta.get(slug) or {}).get("handles") or {}
    out, gone_frames, new_frames = [], [], []
    for slug in sorted(public_stores()):
        sv = served[served["store"] == slug]
        sv = sv.drop_duplicates("article_id").set_index("article_id")
        dry = rows_by_store.get(slug, {})
        crawl = chosen.get(slug, (None, "no rows"))[1]
        matched = sorted(set(sv.index) & set(dry))
        new_ids = sorted(set(dry) - set(sv.index))
        gone_ids = sorted(set(sv.index) - set(dry))
        rel, n_price = [], 0
        for aid in matched:
            old = pd.to_numeric(sv.at[aid, "price_inr"], errors="coerce")
            new = pd.to_numeric(dry[aid].row.get("price_inr"), errors="coerce")
            if pd.notna(old) and pd.notna(new) and old > 0 and abs(new - old) > 0.005:
                n_price += 1
                rel.append((new - old) / old)
        known_handles = {h for h in handles.get(slug, {})}
        gone_handle_present = sum(
            1 for aid in gone_ids if str(sv.at[aid, "pdp_handle"]) in known_handles
        )
        out.append(
            {
                "store": slug,
                "crawl": crawl,
                # which --state file this store's rows came from (1-based, as listed in the header)
                "state": f"#{states.index(chosen[slug][0]) + 1}" if slug in chosen else "",
                "served": len(sv),
                "dry_kept": len(dry),
                "matched": len(matched),
                "match_of_served": round(len(matched) / len(sv), 3) if len(sv) else None,
                "new": len(new_ids),
                "gone": len(gone_ids),
                "gone_handle_still_listed": gone_handle_present,
                "price_changed": n_price,
                "median_rel_change": round(median(rel), 4) if rel else None,
                "median_abs_rel_change": round(median(abs(r) for r in rel), 4) if rel else None,
                "feed_distinct_products": len(handles.get(slug, {})) or None,
            }
        )
        if crawl == "complete":
            gone_frames.append(
                pd.DataFrame(
                    {
                        "store": slug,
                        "title": [sv.at[a, "prod_name"] for a in gone_ids],
                        "path": ["/products/" + str(sv.at[a, "pdp_handle"]) for a in gone_ids],
                    }
                )
            )
            new_frames.append(
                pd.DataFrame(
                    {
                        "store": slug,
                        "title": [dry[a].row.get("prod_name") for a in new_ids],
                        "path": ["/products/" + str(dry[a].row.get("pdp_handle")) for a in new_ids],
                    }
                )
            )
    empty = pd.DataFrame(columns=["store", "title", "path"])
    gone = pd.concat(gone_frames, ignore_index=True) if gone_frames else empty
    new = pd.concat(new_frames, ignore_index=True) if new_frames else empty
    meta = {"states": [str(p) for p in states], "served_public_rows": len(served)}
    return pd.DataFrame(out), gone, new, meta


def to_markdown(table: pd.DataFrame, gone: pd.DataFrame, new: pd.DataFrame, meta: dict) -> str:
    """Markdown report: per-store table, totals over complete stores, two seeded samples."""
    done = table[table["crawl"] == "complete"]
    lines = [
        "# Dry run vs served catalogue (offline)",
        "",
        f"- served rows (public stores): {meta['served_public_rows']}",
        "- states (the `state` column says which one each store's rows came from; the latest COMPLETE"
        " state per store wins, else the latest one with rows):",
        *[f"  - #{i}: `{p}`" for i, p in enumerate(meta["states"], 1)],
        "- join key: `article_id` (Shopify product id); cross-check: `pdp_handle`",
        f"- stores with a COMPLETE crawl: {len(done)} of {len(table)}; totals below cover those only",
        f"- complete stores: served {int(done['served'].sum())}, dry kept {int(done['dry_kept'].sum())}, "
        f"matched {int(done['matched'].sum())}, new {int(done['new'].sum())}, gone {int(done['gone'].sum())}",
        "- `gone_handle_still_listed`: served items missing from the dry run whose handle is still in the"
        " fetched feed; consistent with sold-out or filtered by the build (the handle map holds no"
        " availability, so this is NOT verified)",
        "- price columns: the served prices are an older snapshot; differences mix real price changes with"
        " any adapter difference and cannot be separated offline",
        "- a `partial` store's gone/new are artefacts of its unfinished crawl",
        "",
        "| " + " | ".join(table.columns) + " |",
        "|" + "---|" * len(table.columns),
    ]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in table.itertuples(index=False)]
    for name, frame in (("gone (served, not in dry run)", gone), ("new (in dry run, not served)", new)):
        lines += ["", f"## Sample of {name}: {min(SAMPLE, len(frame))} of {len(frame)} (seed {SEED}, complete stores only)", ""]
        lines += ["| store | title | path |", "|---|---|---|"]
        if len(frame):
            for r in frame.sample(n=min(SAMPLE, len(frame)), random_state=SEED).itertuples(index=False):
                lines.append(f"| {r.store} | {str(r.title)[:80].replace('|', '/')} | {r.path} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """CLI entry."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--catalogue", required=True, type=Path)
    ap.add_argument("--state", required=True, type=Path, action="append")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    table, gone, new, meta = compare(args.catalogue, args.state)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(to_markdown(table, gone, new, meta), encoding="utf-8")
    print(table.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
