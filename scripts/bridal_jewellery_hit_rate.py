"""Bridal jewellery hit rate: how often real jewellery wins the accessory slot (n = 30 seeds).

Composes a ``wedding_guest`` look (no LLM) around each of the same 30 public women's
lehenga/saree/anarkali anchors the ``eval_statistical`` test uses (``sample(30, random_state=42)``)
and counts the looks whose accessory slot holds real jewellery (a jewellery word in the product
type or title, and not a non-garment such as a "Bangle Box"). Two arms in one process: BEFORE sets
``composer.BRIDAL_JEWELLERY_BONUS`` to 0 (the pre-fix scoring), AFTER uses the shipped value.

    python scripts/bridal_jewellery_hit_rate.py --index-dir <unified index dir> \\
        [--json reports/bridal-jewellery/hit_rate.json]

The index is the PUBLIC view (INCLUDE_NON_PUBLIC_STORES must be unset). No .env is loaded, no LLM
or network call is made (set ENCODER_BACKEND=torch and HF_HUB_OFFLINE=1 where no ONNX export exists).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess  # noqa: S404 - read-only `git rev-parse` for provenance
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

N_SEEDS: int = 30
SAMPLE_SEED: int = 42  # matches tests/test_phase_b_gender_slot_coherence.py
JEWELLERY_WORDS: tuple[str, ...] = ("jewel", "necklace", "earring", "bangle", "jhumka")


def is_real_jewellery(item: dict | None) -> bool:
    """Jewellery word in type+title and not a non-garment (box/organiser)."""
    from src.catalogue.hygiene import is_non_fashion_item

    if not item:
        return False
    product_type, name = item.get("product_type"), item.get("prod_name")
    text = f"{product_type or ''} {name or ''}".lower()
    return not is_non_fashion_item(product_type, name) and any(w in text for w in JEWELLERY_WORDS)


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


def run_arm(df: Any, retriever: Any, seeds: list[str]) -> list[dict]:
    """Compose one look per seed; return the accessory slot's pick per look."""
    from src.agents.outfit.composer import compose_outfit

    rows = []
    for seed_id in seeds:
        look = compose_outfit(
            df,
            retriever,
            seed_article_id=seed_id,
            occasion_slug="wedding_guest",
            gender="women",
            brand_gender_default="women",
        )
        acc = next((c for c in look.get("complements", []) if c.get("_slot") == "accessory"), None)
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
                "jewellery": is_real_jewellery(acc),
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-dir", required=True, type=Path)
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
        "occasion": "wedding_guest",
        "bonus_shipped": shipped,
    }
    for arm, bonus in (("before", 0.0), ("after", shipped)):
        composer.BRIDAL_JEWELLERY_BONUS = bonus
        rows = run_arm(df, retriever, seeds)
        filled = sum(1 for r in rows if r["accessory"])
        wins = sum(1 for r in rows if r["jewellery"])
        out[arm] = {"filled": filled, "jewellery": wins, "n": len(rows), "rows": rows}
        print(f"{arm}: accessory filled {filled}/{len(rows)}, real jewellery {wins}/{len(rows)}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    for r in [r for r in out["after"]["rows"] if r["jewellery"]][:3]:
        print("example:", r["seed_title"], "->", r["accessory"])


if __name__ == "__main__":
    main()
