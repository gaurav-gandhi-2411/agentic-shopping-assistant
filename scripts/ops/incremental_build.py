"""Incremental index build from a fetch pass: previous state + fetched feeds -> new state + report.

Reads the pages saved by ``fetch_pass.py --raw-dir`` and its ``--out`` summary (per-store status),
the previous state file (optional on the first run), and writes the new state file plus a JSON and
a markdown report. Rules: docs/ops/incremental-build-rules.md. Core logic: src/refresh/incremental.py.
NOT wired into prod: it writes no index, no bucket and calls no cloud API.

Dry-run command (6e, run by the orchestrator via the catalogue-refresh workflow (publish=false)):
    python scripts/ops/fetch_pass.py --out fetch.json --raw-dir raw --only voylla,libas
    python scripts/ops/incremental_build.py --fetch-summary fetch.json --raw-dir raw \\
        --state-out out/index-state.npz --report-json out/report.json --report-md out/report.md
    # with the previous state: add --state-in prev/index-state.npz

``--embedder fake`` (default) uses deterministic hash vectors and no model or network, for plumbing
checks. ``--embedder real`` loads MiniLM and the CLIP text encoder (the same encoder call as
scripts/build_clip_index.py, ``CLIPEncoder.encode_texts``); no image is downloaded or embedded.
"""

from __future__ import annotations

import argparse
import functools
import gzip
import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from delta_fetch import SITEMAP_FILE  # noqa: E402
from feed_delta_funnel import load_pages  # noqa: E402

from src.refresh import drop_rule  # noqa: E402
from src.refresh import incremental as inc  # noqa: E402
from src.refresh import state as st  # noqa: E402

CLIP_BATCH_SIZE = 64  # build_clip_index.py's default --batch-size


class FakeEmbedder:
    """Deterministic hash-seeded vectors; no model, no network (plumbing and dry checks)."""

    kind = "fake"  # state marker: rows from here can never be published
    model = "hash-fake"

    @staticmethod
    def _vec(key: str, dim: int) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")
        v = np.random.default_rng(seed).standard_normal(dim).astype(np.float32)
        return v / np.linalg.norm(v)

    def embed_text(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec("t" + t, st.TEXT_DIM) for t in texts])

    def embed_clip_text(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec("c" + t, st.CLIP_DIM) for t in texts])


class RealEmbedder:
    """MiniLM and CLIP text embedding of ``search_text``, loaded lazily. Local models only.

    Uses the PRODUCTION encoders (``ENCODER_BACKEND``, default ONNX, files under ``ONNX_MODEL_DIR``
    from ``scripts/export_onnx.py``): ``dense_search.load_text_encoder`` and ``get_clip_encoder`` are
    the same loaders the query path and the index builders call, so index and query vectors cannot
    drift apart. ``ENCODER_BACKEND=torch`` loads sentence-transformers instead (same vectors).
    """

    kind = "real"
    model = ""  # set from config in __init__

    def __init__(self) -> None:
        import yaml  # noqa: PLC0415 - heavy deps only when this embedder is chosen

        from src.retrieval.clip_encoder import get_clip_encoder  # noqa: PLC0415
        from src.retrieval.dense_search import load_text_encoder  # noqa: PLC0415

        cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
        self._text = load_text_encoder(cfg["retrieval"]["dense_model"])
        self._text_batch = int(cfg["retrieval"]["dense_batch_size"])
        self._clip = get_clip_encoder(cfg["clip"]["model"])
        self.model = f"{cfg['retrieval']['dense_model']}+{cfg['clip']['model']}"

    def embed_text(self, texts: list[str]) -> np.ndarray:
        """Same call as ``DenseRetriever.build_index``: batch 128, L2-normalised, float32."""
        return np.asarray(
            self._text.encode(
                texts,
                batch_size=self._text_batch,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )

    def embed_clip_text(self, texts: list[str]) -> np.ndarray:
        """Same call as build_clip_index.py: ``encode_texts`` per batch of 64, then vstack."""
        parts = [
            self._clip.encode_texts(texts[i : i + CLIP_BATCH_SIZE])
            for i in range(0, len(texts), CLIP_BATCH_SIZE)
        ]
        return np.vstack(parts).astype(np.float32)


def make_prepare(brands: dict[str, object]):  # noqa: ANN201
    """Real ``prepare``: replay the build filters on a store's products (same path as the funnel).

    normalize -> adapt_feed -> religious decor / no description / dedupe ->
    ``build_unified_index._clean_brand_catalogue`` (mojibake, saree, fabric, colour, hygiene,
    allowed categories). The CSV round trip mirrors the real build.
    """

    def prepare(slug: str, products: list[dict]) -> list[dict]:
        import contextlib  # noqa: PLC0415

        import download_shopify as ds  # noqa: PLC0415
        import pandas as pd  # noqa: PLC0415
        from build_unified_index import _clean_brand_catalogue  # noqa: PLC0415

        from src.catalogue.adapter import adapt_feed  # noqa: PLC0415
        from src.catalogue.cleaning import drop_religious_decor_items  # noqa: PLC0415

        if not products:
            return []
        with contextlib.redirect_stdout(io.StringIO()):
            norm = ds.normalize(products, "")
        if norm.empty:
            return []
        with tempfile.TemporaryDirectory() as td:
            csv = Path(td) / f"{slug}.csv"
            norm.to_csv(csv, index=False, encoding="utf-8")
            ad = adapt_feed(pd.read_csv(csv), brands[slug])
        ad, _ = drop_religious_decor_items(ad)
        ad = ad.dropna(subset=["detail_desc"]).drop_duplicates("article_id").reset_index(drop=True)
        ad["store"] = slug
        ad, _ = _clean_brand_catalogue(slug, ad)
        return ad.to_dict("records")

    return prepare


def load_brands(slugs: list[str]) -> dict[str, object]:
    """Brand config stand-in per slug from brands/<slug>.yaml (sizing system, gender default)."""
    import yaml  # noqa: PLC0415

    out: dict[str, object] = {}
    for slug in slugs:
        cfg = yaml.safe_load((ROOT / "brands" / f"{slug}.yaml").read_text(encoding="utf-8"))
        out[slug] = SimpleNamespace(
            sizing_system=cfg.get("sizing_system", "IN"),
            gender_default=cfg.get("gender_default", "women"),
        )
    return out


def load_feeds(
    summary: dict, raw_dir: Path, evidence: dict[str, dict] | None = None
) -> list[inc.FeedStore]:
    """FeedStores from a fetch summary and its raw pages.

    A legacy ``fetch_pass`` ``ok`` store with no saved pages is reported as ``no_pages`` (carried
    over): failing closed beats rebuilding a store from nothing. A ``delta_fetch`` store (summary
    row has ``meta``) is incremental: its pages hold only new/changed products, an empty page set is
    legitimate, and ``known_ids`` (the ids of every handle in the meta) is informational: it never
    drops a row (only a complete sitemap does), the builder just counts what it would have.
    ``evidence``: per store, what ``drop_evidence.py`` collected for the drop rule.
    """
    evidence = evidence or {}
    feeds: list[inc.FeedStore] = []
    for s in summary["stores"]:
        meta = s.get("meta")
        if meta is not None and s["status"] in (inc.OK, inc.PARTIAL):
            known = {v[0] for v in meta["handles"].values() if v[0]}
            handles = (
                load_sitemap_handles(raw_dir, s["slug"]) if s.get("sitemap_complete") else None
            )
            complete = handles is not None
            if handles is None and (s.get("sitemap_first") or s.get("sitemap_error")):
                # A store whose sitemap was unusable but whose crawl went ahead or was kept: an
                # empty, not-complete set makes the builder refuse the drop ("sitemap_not_complete")
                # and raise the alert, where None would read as a silent no_sitemap.
                handles = frozenset()
            feeds.append(
                inc.FeedStore(
                    s["slug"],
                    s["status"],
                    incremental=True,
                    known_ids=known if meta.get("crawl") == "complete" else None,
                    meta=meta,
                    loader=functools.partial(load_pages_latest, raw_dir, s["slug"]),
                    sitemap_handles=handles,
                    sitemap_complete=complete,
                    known_authoritative=s.get("page_mode") == "complete",
                    sitemap_children=s.get("sitemap_children"),
                    listing_reused=bool(s.get("listing_reused")),
                    evidence=evidence.get(s["slug"]),
                )
            )
            continue
        if s["status"] != inc.OK:
            feeds.append(
                inc.FeedStore(
                    s["slug"],
                    s["status"],
                    sitemap_children=s.get("sitemap_children"),
                    evidence=evidence.get(s["slug"]),
                )
            )
            continue
        has_pages = any(raw_dir.glob(f"{s['slug']}__p*.json.gz"))
        feeds.append(
            inc.FeedStore(
                s["slug"],
                inc.OK if has_pages else "no_pages",
                loader=functools.partial(load_pages, raw_dir, s["slug"]) if has_pages else None,
            )
        )
    return feeds


def load_sitemap_handles(raw_dir: Path, slug: str) -> frozenset[str] | None:
    """This run's full sitemap handle set for ``slug``, or None when absent/unreadable/empty.

    None means "could not verify": the builder then drops nothing for the store (fail closed).
    """
    f = raw_dir / SITEMAP_FILE.format(slug=slug)
    try:
        handles = json.loads(gzip.decompress(f.read_bytes()))["handles"]
        out = frozenset(str(h) for h in handles)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return out or None


def load_pages_latest(raw_dir: Path, slug: str) -> list[dict]:
    """Distinct products of ``<slug>__pNNNN.json.gz`` files, the NEWEST file winning per id.

    ``delta_fetch`` numbers its page files after any already in the directory, so a re-fetched
    product (changed since an earlier run whose build never finished) supersedes the older copy.
    """
    seen: set[object] = set()
    out: list[dict] = []
    for f in sorted(raw_dir.glob(f"{slug}__p*.json.gz"), reverse=True):
        for p in json.loads(gzip.decompress(f.read_bytes()))["products"]:
            if p.get("id") not in seen:
                seen.add(p.get("id"))
                out.append(p)
    return out


def main(argv: list[str] | None = None) -> int:
    """CLI entry. Exit 0 on success, 2 when the previous state is unreadable (fail closed)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fetch-summary", required=True, type=Path)
    ap.add_argument("--raw-dir", required=True, type=Path)
    ap.add_argument("--state-in", type=Path, default=None)
    ap.add_argument("--state-out", required=True, type=Path)
    ap.add_argument("--report-json", required=True, type=Path)
    ap.add_argument("--report-md", required=True, type=Path)
    ap.add_argument(
        "--evidence",
        type=Path,
        default=None,
        help="drop-evidence.json of this run (drop_evidence.py); without it a triggered store "
        "keeps every row",
    )
    ap.add_argument(
        "--executes-drops",
        action="store_true",
        help="this build will be published: corroborated drops move the stored listed count",
    )
    ap.add_argument("--embedder", choices=("fake", "real"), default="fake")
    ap.add_argument(
        "--require-publishable",
        action="store_true",
        help="refuse (exit 2) when the embedder is fake or any previous row came from the fake "
        "embedder / has no marker on a non-seed state; also checks the new state",
    )
    args = ap.parse_args(argv)

    try:
        prev = st.read_state(args.state_in) if args.state_in else st.IndexState()
    except (st.StateError, OSError, ValueError) as exc:
        print(f"refusing to build: {exc}", file=sys.stderr)
        return 2
    if args.require_publishable:
        reasons = ["the current embedder is fake"] if args.embedder == "fake" else []
        reasons += [f"previous state: {r}" for r in st.publish_blockers(prev)]
        if reasons:
            print(f"refusing to build a publishable output: {'; '.join(reasons)}", file=sys.stderr)
            return 2
    # Unreadable evidence never stops a build: without it a triggered store keeps its rows.
    saved, unread = drop_rule.read_evidence(args.evidence) if args.evidence else ({}, [])
    damaged = sorted({*unread, *(drop_rule.restarted_in(args.evidence) if args.evidence else [])})
    summary = json.loads(args.fetch_summary.read_text(encoding="utf-8"))
    lost = [s["slug"] for s in summary["stores"]] if drop_rule.EVERY_STORE in unread else unread
    feeds = load_feeds(summary, args.raw_dir, drop_rule.with_counts(saved, prev.store_meta, lost))
    brands = load_brands([f.slug for f in feeds if f.status in (inc.OK, inc.PARTIAL)])
    embedder = RealEmbedder() if args.embedder == "real" else FakeEmbedder()
    res = inc.build_incremental(
        feeds, prev, make_prepare(brands), embedder, executes_drops=args.executes_drops
    )
    if args.require_publishable and (blockers := st.publish_blockers(res.state)):
        print(f"refusing: the new state is not publishable: {'; '.join(blockers)}", file=sys.stderr)
        return 2
    res.report["evidence_restarted"] = damaged
    if damaged:
        res.report["warnings"].append(f"evidence unreadable, collected again: {', '.join(damaged)}")
    st.write_state(res.state, args.state_out)
    args.report_json.write_text(json.dumps(res.report, indent=1), encoding="utf-8")
    args.report_md.write_text(inc.to_markdown(res.report), encoding="utf-8")
    print(json.dumps(res.report["totals"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
