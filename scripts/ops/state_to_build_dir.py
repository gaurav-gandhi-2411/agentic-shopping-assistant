"""Index-state file -> the index files of one build directory (catalogue refresh, build stage 2).

    python -X utf8 -I scripts/ops/state_to_build_dir.py --state out/index-state.npz --out-dir out/build

``incremental_build.py`` writes only a state file (rows + MiniLM and CLIP text vectors). The loader
and ``make_build_manifest.py`` need the served layout, so this writes it, WITHOUT re-embedding
anything (the vectors are the state's):

    dense.faiss + dense_article_ids.npy   IndexFlatIP over the state's MiniLM vectors
    clip.faiss  + clip_article_ids.npy    IndexFlatIP over the state's CLIP text vectors
    bm25.pkl    + bm25_article_ids.npy    BM25 over ``search_text`` (the production tokenizer)
    catalogue.parquet                     the state rows, same order as every id file
    crawl_state.json.gz                   crawl position per store (for the next seeded run; never
                                          listed in the manifest, never read by the API)

It is the inverse of ``seed_state_from_served.py`` (a test round-trips them). It refuses (exit 2) an
empty state, a row without ``search_text``/``article_id``, duplicate (store, article_id) pairs or
vectors of the wrong dimension, and an ``--out-dir`` that already holds files: a build directory is
written once, never over something else. No manifest is written here (the orchestrator does that).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.refresh import incremental as inc  # noqa: E402
from src.refresh import state as st  # noqa: E402


class ExportError(Exception):
    """The state cannot become a consistent build directory."""


def _flat_index(vectors: np.ndarray, dim: int, label: str):  # noqa: ANN202 - faiss is lazy
    import faiss  # noqa: PLC0415 - heavy; only needed here

    if vectors.ndim != 2 or vectors.shape[1] != dim:
        raise ExportError(f"{label} vectors have shape {vectors.shape}, expected (n, {dim})")
    index = faiss.IndexFlatIP(dim)
    index.add(np.ascontiguousarray(vectors, dtype=np.float32))
    return index


def export_build_dir(state: st.IndexState, out_dir: Path) -> dict[str, int]:
    """Write the index files for ``state`` into the new directory ``out_dir``; return per-store counts."""
    import faiss  # noqa: PLC0415

    from src.retrieval.sparse_search import SparseRetriever  # noqa: PLC0415

    if not state.rows:
        raise ExportError("state has no rows")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ExportError(f"{out_dir} is not empty: a build directory is written once")
    cat, text, clip = inc.index_arrays(state)
    for col in ("article_id", "store", "search_text"):
        if col not in cat.columns or cat[col].isna().any():
            raise ExportError(f"catalogue rows without {col!r}")
    if cat.duplicated(["store", "article_id"]).any():
        raise ExportError("duplicate (store, article_id) in the state")
    # The serving loaders key on article_id ALONE (hybrid_search.py set_index, sparse_search.py
    # _id_to_pos), so an id shared by two stores would silently shadow one of the products.
    if cat.duplicated(["article_id"]).any():
        dups = sorted(cat.loc[cat.duplicated(["article_id"], keep=False), "article_id"].unique())
        raise ExportError(f"article_id shared across stores, e.g. {dups[:3]}")
    dense_index = _flat_index(text, st.TEXT_DIM, "MiniLM")
    clip_index = _flat_index(clip, st.CLIP_DIM, "CLIP")

    out_dir.mkdir(parents=True, exist_ok=True)
    ids = cat["article_id"].to_numpy().astype(str)
    faiss.write_index(dense_index, str(out_dir / "dense.faiss"))
    np.save(str(out_dir / "dense_article_ids.npy"), ids)
    faiss.write_index(clip_index, str(out_dir / "clip.faiss"))
    np.save(str(out_dir / "clip_article_ids.npy"), ids)
    SparseRetriever({}).build_index(cat, out_dir)  # bm25.pkl + bm25_article_ids.npy
    cat.to_parquet(out_dir / "catalogue.parquet")
    # where each store's crawl stands, so the next bucket-seeded run resumes instead of restarting
    st.write_crawl_state(
        state.store_meta, out_dir / "catalogue.parquet", out_dir / st.CRAWL_STATE_FILE
    )
    return {str(k): int(v) for k, v in cat["store"].value_counts().sort_index().items()}


def main(argv: list[str] | None = None) -> int:
    """CLI entry. Exit 0 on success, 2 when the state is unreadable or inconsistent."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--state", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument(
        "--require-publishable",
        action="store_true",
        help="refuse (exit 2) when any row came from the fake embedder or has no marker (non-seed)",
    )
    a = ap.parse_args(argv)
    try:
        state = st.read_state(a.state)
        if a.require_publishable and (blockers := st.publish_blockers(state)):
            raise ExportError("not publishable: " + "; ".join(blockers))
        counts = export_build_dir(state, a.out_dir)
    except (ExportError, st.StateError, OSError, ValueError) as exc:
        print(f"refusing to export: {exc}", file=sys.stderr)
        return 2
    print(f"exported {sum(counts.values())} rows, {len(counts)} stores -> {a.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
