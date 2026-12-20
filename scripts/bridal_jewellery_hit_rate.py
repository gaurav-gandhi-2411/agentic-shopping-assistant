"""Bridal jewellery hit rate: how often real jewellery wins the accessory slot (n = 30 seeds each).

Composes a look (no LLM) for each formal-ethnic occasion around the same 30 public women's
lehenga/saree/anarkali anchors the ``eval_statistical`` test uses (``sample(30, random_state=42)``)
and counts the looks whose accessory slot holds real bridal jewellery. "Real" is the composer's own
narrow definition, ``composer.bridal_jewellery_family`` (necklace, earrings, maang tikka, bangles,
nath; no hair ornaments, belts, brooches, cufflinks, rings, anklets, hampers, gift sets, boxes).
Two arms in one process: BEFORE sets ``composer.BRIDAL_JEWELLERY_BONUS`` to 0 (the pre-fix
scoring), AFTER uses the shipped value. Per arm and occasion it reports the per-family breakdown,
the distinct-piece count and the top store's share of the 30 looks.

    python scripts/bridal_jewellery_hit_rate.py --index-dir <unified index dir> \\
        [--occasions wedding_guest,sangeet,reception] [--json reports/bridal-jewellery/hit_rate.json]

The index is the PUBLIC view (INCLUDE_NON_PUBLIC_STORES must be unset). No .env is loaded, no LLM
or network call is made (set ENCODER_BACKEND=torch and HF_HUB_OFFLINE=1 where no ONNX export exists).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess  # noqa: S404 - read-only `git rev-parse` for provenance
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

N_SEEDS: int = 30
SAMPLE_SEED: int = 42  # matches tests/test_phase_b_gender_slot_coherence.py
DEFAULT_OCCASIONS: str = "wedding_guest,sangeet,reception"


def pick_seeds(df: Any) -> list[str]:
    """The 30 public women's lehenga/saree/anarkali anchors (deterministic, random_state=42)."""
    from src.config.store_registry import public_stores

    product_types = df["facets"].apply(
        lambda f: ((f.get("product_type_name") if isinstance(f, dict) else "") or "").lower()
    )
    anchors = df[
        (df["gender"] == "women")
        & product_types.isin(["lehenga", "saree", "anarkali"])
        & df["store"].str.lower().isin(public_stores())
    ]
    return anchors.sample(N_SEEDS, random_state=SAMPLE_SEED)["article_id"].astype(str).tolist()


def run_arm(df: Any, retriever: Any, seeds: list[str], occasion: str) -> list[dict]:
    """Compose one look per seed; return the accessory slot's pick per look."""
    from src.agents.outfit.composer import bridal_jewellery_family, compose_outfit

    rows = []
    for seed_id in seeds:
        look = compose_outfit(
            df,
            retriever,
            seed_article_id=seed_id,
            occasion_slug=occasion,
            gender="women",
            brand_gender_default="women",
        )
        acc = next((c for c in look.get("complements", []) if c.get("_slot") == "accessory"), None)
        family = bridal_jewellery_family(acc) if acc else None
        rows.append(
            {
                "seed": seed_id,
                "seed_title": (look.get("seed_item") or {}).get("prod_name"),
                "accessory": None
                if acc is None
                else {
                    "store": acc.get("store"),
                    "product_type": acc.get("product_type"),
                    "title": acc.get("prod_name"),
                    "price_inr": acc.get("price_inr"),
                },
                "family": family,
                "jewellery": family is not None,
            }
        )
    return rows


def summarise(rows: list[dict]) -> dict[str, Any]:
    """Counts for one arm: filled, real jewellery, per-family, distinct pieces, top store share."""
    picked = [r["accessory"] for r in rows if r["accessory"]]
    pieces = Counter((a["store"], a["title"]) for a in picked)
    stores = Counter(a["store"] for a in picked)
    top_store, top_n = stores.most_common(1)[0] if stores else (None, 0)
    return {
        "n": len(rows),
        "filled": len(picked),
        "jewellery": sum(1 for r in rows if r["jewellery"]),
        "families": dict(Counter(r["family"] or "not bridal jewellery" for r in rows)),
        "distinct_pieces": len(pieces),
        "top_store": top_store,
        "top_store_share": f"{top_n}/{len(picked)}",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-dir", required=True, type=Path)
    ap.add_argument("--occasions", default=DEFAULT_OCCASIONS)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    if os.environ.get("INCLUDE_NON_PUBLIC_STORES"):
        sys.exit("INCLUDE_NON_PUBLIC_STORES is set; this measurement is the public view only")

    from scripts import outfit_compose_snapshot as snap
    from src.agents.outfit import composer

    retriever, df = snap.load_retriever(args.index_dir)
    seeds = pick_seeds(df)
    shipped = composer.BRIDAL_JEWELLERY_BONUS
    out: dict[str, Any] = {
        "commit": subprocess.run(  # noqa: S603, S607
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip(),
        "n_seeds": len(seeds),
        "bonus_shipped": shipped,
        "occasions": {},
    }
    for occasion in args.occasions.split(","):
        out["occasions"][occasion] = {}
        for arm, bonus in (("before", 0.0), ("after", shipped)):
            composer.BRIDAL_JEWELLERY_BONUS = bonus
            rows = run_arm(df, retriever, seeds, occasion)
            summary = summarise(rows)
            picks = [
                [
                    r["seed_title"],
                    (r["accessory"] or {}).get("store"),
                    (r["accessory"] or {}).get("title"),
                ]
                for r in rows
            ]
            out["occasions"][occasion][arm] = {
                **summary,
                **({"picks": picks} if arm == "after" else {}),
            }
            print(
                f"{occasion} {arm}: filled {summary['filled']}/{summary['n']}, "
                f"bridal jewellery {summary['jewellery']}/{summary['n']}, "
                f"families {summary['families']}, distinct {summary['distinct_pieces']}, "
                f"top store {summary['top_store']} {summary['top_store_share']}"
            )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    first = args.occasions.split(",")[0]
    for p in out["occasions"][first]["after"]["picks"][:10]:
        print("pick:", p)


if __name__ == "__main__":
    main()
