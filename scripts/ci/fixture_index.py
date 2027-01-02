"""Build the small test index from rows that are already committed as test fixtures. No bucket, no network.

    python scripts/ci/fixture_index.py --out data/processed

CI's backend job runs the index tests on this index instead of downloading the real one on every run
(docs/ops/ci-index-cost.md). It holds 272 rows: the products of the rerank pools (``evals/fixtures/rerank_*``)
and the invented items of the grounding harness. ``unified/`` and the flat layout are both written, because
the tests read both.

A directory that holds a real index is never overwritten: every directory written here carries the file
``FIXTURE_INDEX``, and one with a catalogue but without it is refused.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FIXTURES = ROOT / "evals" / "fixtures"
MARKER = "FIXTURE_INDEX"
# The special cases are hand-written and name no store; any public store will do.
DEFAULT_STORE = "libas"


def _items() -> list[dict[str, Any]]:
    """Every committed fixture product, the fullest record first."""
    out: list[dict[str, Any]] = []
    for pool in sorted((FIXTURES / "rerank_chip_pools").glob("chip*.json")):
        out += json.loads(pool.read_text(encoding="utf-8"))["items"]
    out += json.loads((FIXTURES / "grounding_catalogue.json").read_text(encoding="utf-8"))["items"]
    cases = json.loads((FIXTURES / "rerank_special_cases.json").read_text(encoding="utf-8"))["cases"]
    return out + [item for case in cases for item in case["items"]]


def _row(item: dict[str, Any]) -> dict[str, Any]:
    """One catalogue row; what a fixture leaves out gets the catalogue's own placeholder."""
    gender = item.get("gender") or "unisex"
    return {
        "article_id": str(item["article_id"]),
        "prod_name": item.get("prod_name") or item["display_name"],
        "product_type_name": item["product_type"],
        "product_group_name": "N/A",
        "graphical_appearance_name": "N/A",
        "colour_group_name": item.get("colour") or "N/A",
        "department_name": item.get("department") or "N/A",
        "index_group_name": {"women": "Ladieswear", "men": "Menswear"}.get(gender, "N/A"),
        "garment_group_name": "N/A",
        "detail_desc": item.get("detail_desc") or "",
        "price_inr": float(item["price_inr"]),
        "size_system": "IN",
        "pdp_handle": item.get("pdp_handle") or f"fixture-{item['article_id']}",
        "image_url": "",
        "pdp_live": None,
        "gender": gender,
        "type_confidence": "high",
        "store": item.get("store") or DEFAULT_STORE,
    }


def fixture_catalogue() -> pd.DataFrame:
    """The fixture rows with the derived columns the real build computes, one row per product."""
    from src.catalogue.cleaning import recompute_derived_columns

    rows = {r["article_id"]: r for r in reversed([_row(i) for i in _items()])}
    df = pd.DataFrame([rows[k] for k in sorted(rows)])
    return recompute_derived_columns(df)


def build(out: Path) -> int:
    """Write the index to ``out`` and ``out/unified``; returns the number of rows."""
    from src.catalogue.loader import load_config
    from src.retrieval.dense_search import DenseRetriever
    from src.retrieval.sparse_search import SparseRetriever

    unified = out / "unified"
    for d in (out, unified):
        if (d / "catalogue.parquet").exists() and not (d / MARKER).exists():
            raise SystemExit(f"{d} holds a real index: not overwritten")
    unified.mkdir(parents=True, exist_ok=True)
    df = fixture_catalogue()
    (unified / MARKER).write_text(f"{len(df)} rows, scripts/ci/fixture_index.py\n", encoding="utf-8")
    config = load_config()
    df.to_parquet(unified / "catalogue.parquet", index=False)
    DenseRetriever(config).build_index(df, unified)
    SparseRetriever(config).build_index(df, unified)
    for f in unified.iterdir():
        shutil.copyfile(f, out / f.name)
    return len(df)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "processed")
    print(f"fixture index: {build(ap.parse_args().out)} rows")
