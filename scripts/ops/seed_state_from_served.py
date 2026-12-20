"""Seed an index-state file from the SERVED index, so a rollout's previous state IS the catalogue
users search today (R3 6e).

    python -X utf8 -I scripts/ops/seed_state_from_served.py \
        --catalogue data/processed/unified/catalogue.parquet \
        --dense-index data/processed/unified/dense.faiss \
        --dense-ids data/processed/unified/dense_article_ids.npy \
        --clip-index data/processed/clip/unified/clip.faiss \
        --clip-ids data/processed/clip/unified/clip_article_ids.npy \
        --out seed/index-state.npz

READ-ONLY on the served files (nothing is written next to them; ``--out`` inside a served file's
directory is refused). Every catalogue row becomes a state row with its EXISTING MiniLM vector
(``dense.faiss``) and CLIP text vector (``clip.faiss``, same row order); the handle is the
catalogue's ``pdp_handle`` (kept in the row JSON, where the sitemap-drop rule reads it).

Fails loudly (exit 2) when the pieces do not line up: row counts differ between catalogue, the two
indices and the two id files, the id files differ from the catalogue's ``article_id`` order, ids are
duplicated within a store, or a vector dimension is not the state's. ``content_hash`` is a
sentinel (``served-seed``): the served index carries no Shopify content hash, so the first fetch
of an item reads as "changed" and reuses its vectors when ``search_text`` is identical.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.refresh import state as st  # noqa: E402
from src.refresh.incremental import _clean_row  # noqa: E402

SEED_HASH = st.SEED_CONTENT_HASH


class SeedError(Exception):
    """The served pieces are inconsistent: the seed would misalign vectors and rows."""


def _read_flat(path: Path, dim: int, label: str) -> np.ndarray:
    import faiss  # noqa: PLC0415 - only needed here

    index = faiss.read_index(str(path))
    if index.d != dim:
        raise SeedError(f"{label} index dim {index.d} != state dim {dim}")
    # reconstruct_n is the typed public API; for the flat indices seeded here it returns the stored
    # vectors verbatim (get_xb needed an untyped SWIG pointer round trip).
    return np.asarray(index.reconstruct_n(0, index.ntotal), dtype=np.float32).reshape(index.ntotal, dim).copy()


def build_seed(
    catalogue: Path,
    dense_index: Path,
    dense_ids: Path,
    clip_index: Path,
    clip_ids: Path,
) -> st.IndexState:
    """The served catalogue as a state; raises ``SeedError`` unless every piece lines up."""
    import pandas as pd  # noqa: PLC0415

    cat = pd.read_parquet(catalogue)
    for col in ("article_id", "store", "pdp_handle"):
        if col not in cat.columns:
            raise SeedError(f"catalogue has no {col!r} column")
    n = len(cat)
    text = _read_flat(dense_index, st.TEXT_DIM, "dense")
    clip = _read_flat(clip_index, st.CLIP_DIM, "clip")
    d_ids = np.load(dense_ids, allow_pickle=False).astype(str)
    c_ids = np.load(clip_ids, allow_pickle=False).astype(str)
    counts = {
        "catalogue": n,
        "dense vectors": len(text),
        "clip vectors": len(clip),
        "dense ids": len(d_ids),
        "clip ids": len(c_ids),
    }
    if len(set(counts.values())) != 1:
        raise SeedError(f"row counts differ: {counts}")
    cat_ids = cat["article_id"].astype(str).to_numpy()
    if not (d_ids == cat_ids).all():
        raise SeedError("dense_article_ids order differs from the catalogue article_id order")
    if not (c_ids == cat_ids).all():
        raise SeedError("clip_article_ids order differs from the catalogue article_id order")
    stores = cat["store"].fillna("").astype(str).str.lower().to_numpy()
    if pd.Series(list(zip(stores, cat_ids, strict=True))).duplicated().any():
        raise SeedError("duplicate (store, article_id) in the catalogue")
    records = cat.to_dict("records")
    rows = [
        st.StateRow(
            store=str(stores[i]),
            article_id=str(cat_ids[i]),
            content_hash=SEED_HASH,
            row=_clean_row(records[i]),
            text_vec=text[i],
            clip_vec=clip[i],
            embedder="seed",
        )
        for i in range(n)
    ]
    status = {s: "ok" for s in sorted(set(stores))}
    return st.IndexState(rows, status, "served-seed", {})


def main(argv: list[str] | None = None) -> int:
    """CLI entry. Exit 0 on success, 2 when the served pieces are inconsistent or unreadable."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("catalogue", "dense-index", "dense-ids", "clip-index", "clip-ids", "out"):
        ap.add_argument(f"--{name}", required=True, type=Path)
    a = ap.parse_args(argv)
    served = [a.catalogue, a.dense_index, a.dense_ids, a.clip_index, a.clip_ids]
    out_dir = a.out.resolve().parent
    if any(out_dir == p.resolve().parent for p in served):
        print("refusing: --out must not be in a served file's directory", file=sys.stderr)
        return 2
    try:
        state = build_seed(*served)
    except (SeedError, OSError, ValueError) as exc:
        print(f"refusing to seed: {exc}", file=sys.stderr)
        return 2
    st.write_state(state, a.out)
    by_store: dict[str, int] = {}
    for r in state.rows:
        by_store[r.store] = by_store.get(r.store, 0) + 1
    print(f"seeded {len(state.rows)} rows, {len(by_store)} stores -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
