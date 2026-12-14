"""Incremental index builder core: fetched feeds + previous state -> new state + report.

Pure orchestration. The two expensive or I/O parts are injected: ``prepare`` (feed products -> clean
catalogue rows; the real one replays the repo's build filters) and an ``Embedder`` (MiniLM and CLIP
text vectors of ``search_text``). Tests use fakes; nothing here touches the network. Rules, in order
of application:
docs/ops/incremental-build-rules.md (committed before this code).
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

import numpy as np
import pandas as pd

from src.refresh.gender_hygiene import (
    AMBIGUOUS,
    CORRECTED,
    HYPHENATED_REASON,
    resolve_gender,
)
from src.refresh.state import IndexState, StateRow

OK = "ok"
PARTIAL = "partial"  # incremental fetch stopped early (budget / 429): progress kept, cursor saved
SHRINK_GUARD_RATIO = 0.5  # an "ok" store below this share of its previous rows is carried over
SHRINK_GUARD_MIN_PREVIOUS = 20  # ... but only when it had at least this many rows
# Rollout rule (architect decision), every store with an incremental feed (partial AND ok): rows of
# the BASE (the previous state; the rollout seeds it from the served catalogue) whose handle is
# absent from the store's CURRENT FULL sitemap are dropped; the rest are carried over. A drop larger
# than this share of the base is logged loudly (it is only ever applied with a complete sitemap).
SITEMAP_DROP_LARGE_RATIO = 0.6

log = logging.getLogger(__name__)


class Embedder(Protocol):
    """Text embedding of ``search_text`` into the two spaces prod uses (rows x dim, float32)."""

    def embed_text(self, texts: list[str]) -> np.ndarray:
        """MiniLM sentence vectors (the dense index), L2-normalised."""
        ...

    def embed_clip_text(self, texts: list[str]) -> np.ndarray:
        """CLIP text vectors (the clip.faiss index, same path as build_clip_index.py)."""
        ...


# prepare(slug, shopify_products) -> clean catalogue rows (article_id, prod_name, gender,
# search_text, image_url, ...) for the products that survive the build filters.
Prepare = Callable[[str, list[dict]], list[dict]]


@dataclass
class FeedStore:
    """One store's fetch outcome as the builder sees it (``products`` empty unless ok)."""

    slug: str
    status: str
    products: list[dict] = field(default_factory=list)
    # Change-driven fetch (scripts/ops/delta_fetch.py): ``products`` holds only this run's new or
    # changed items, so previous rows that were not fetched are RETAINED, not dropped.
    # ``known_ids`` (when not None) is the complete set of ids the store still lists; retained rows
    # outside it are gone. ``meta`` is the new fetch cursor/handles to persist in the state.
    incremental: bool = False
    known_ids: set[str] | None = None
    meta: dict[str, Any] | None = None
    # When set, called once for this store instead of reading ``products`` (keeps the raw JSON of
    # all stores from sitting in memory at once; ``products`` is then empty).
    loader: Callable[[], list[dict]] | None = None
    # Handles of the store's CURRENT full sitemap (every product sitemap read this run) and whether
    # that read is affirmed complete. An incremental store drops base rows absent from it; ``None``,
    # an empty set or ``sitemap_complete=False`` means "could not verify": nothing is dropped.
    sitemap_handles: frozenset[str] | None = None
    sitemap_complete: bool = False
    # True when this run read the store's WHOLE feed (a complete page-mode pass): ``known_ids`` is
    # then authoritative even where the sitemap rule applies. Otherwise ``known_ids`` (handles
    # fetched in earlier runs) is ignored whenever the sitemap rule applies: it can lag the sitemap.
    known_authoritative: bool = False


@dataclass
class BuildResult:
    """New state plus the report (JSON-safe dict) and the gender correction log."""

    state: IndexState
    report: dict[str, Any]


def _price(p: dict) -> float | None:
    variants = p.get("variants") or []
    try:
        v = float(variants[0].get("price")) if variants else None
    except (TypeError, ValueError):
        return None
    return v if v and v > 0 else None


def _tags(p: dict) -> list[str]:
    tags = p.get("tags") or []
    if isinstance(tags, str):  # /products.json returns a list; the admin API a comma string
        tags = tags.split(",")
    return sorted(str(t).strip() for t in tags if str(t).strip())


def item_view(p: dict) -> dict[str, Any]:
    """The hashed fields of a Shopify product, plus whether it is purchasable (in stock, priced).

    ``tags`` is carried for gender hygiene and ``image_url`` for reference; neither is hashed.
    """
    variants = p.get("variants") or []
    images = p.get("images") or []
    price = _price(p)
    return {
        "id": str(p.get("id", "")),
        "title": str(p.get("title", "")).strip(),
        "price": price,
        "available": any(v.get("available") is True for v in variants),
        # No variant says anything about availability (e.g. a single-product ``/products/<h>.json``
        # body): unknown is NOT available. Such a product is excluded, never assumed in stock.
        "availability_known": any(isinstance(v.get("available"), bool) for v in variants),
        "image_url": (images[0].get("src") if images else None),
        "tags": _tags(p),
        "product_type": str(p.get("product_type", "")).strip(),
        "description": str(p.get("body_html") or "").strip(),
    }


def content_hash(item: dict[str, Any]) -> str:
    """sha256 of [title, product_type, description, price, available] (rules doc section 1)."""
    payload = [
        item["title"],
        item["product_type"],
        item["description"],
        item["price"],
        item["available"],
    ]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()


def _jsonable(v: Any) -> Any:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, np.generic):
        return _jsonable(v.item())
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_jsonable(x) for x in v]
    if v is pd.NA or v is pd.NaT:
        return None
    return v


def _clean_row(row: dict) -> dict:
    return {str(k): _jsonable(v) for k, v in row.items()}


APPLIED = "applied"  # sitemap_note: the drop rule ran and nothing unusual happened


def plan_sitemap_drop(
    prev_rows: dict[str, StateRow], handles: frozenset[str] | None, complete: bool
) -> tuple[set[str], str, int, int]:
    """``(ids to drop, note, base_matched, base_absent)`` for the base rows against the sitemap.

    Fails closed: anything short of a complete, non-empty sitemap that overlaps the stored handles
    drops nothing. Rows without a ``pdp_handle`` cannot be checked and are kept. Notes: ``applied``
    (rule ran, nothing unusual), ``no_sitemap``, ``sitemap_not_complete``, ``sitemap_empty``,
    ``no_handle_overlap`` (refused: handles never match, likely a key mismatch) or ``large_drop``
    (applied, more than ``SITEMAP_DROP_LARGE_RATIO`` of the base). ``base_matched`` /
    ``base_absent`` count base rows whose handle is / is not in the sitemap (0 when the sitemap
    was unavailable, so nothing could be compared).
    """
    if handles is None:
        return set(), "no_sitemap", 0, 0
    if not complete:
        return set(), "sitemap_not_complete", 0, 0
    if not handles:
        return set(), "sitemap_empty", 0, 0
    absent: set[str] = set()
    matched = 0
    for aid, r in prev_rows.items():
        h = r.row.get("pdp_handle")
        if not isinstance(h, str) or not h:
            continue
        if h in handles:
            matched += 1
        else:
            absent.add(aid)
    if len(prev_rows) >= SHRINK_GUARD_MIN_PREVIOUS and matched == 0:
        return set(), "no_handle_overlap", matched, len(absent)
    if len(absent) > SITEMAP_DROP_LARGE_RATIO * len(prev_rows):
        return absent, "large_drop", matched, len(absent)
    return absent, APPLIED, matched, len(absent)


def _empty_store_report(slug: str, status: str) -> dict[str, Any]:
    return {
        "slug": slug,
        "status": status,
        "fetched": 0,
        "kept": 0,
        "unchanged": 0,
        "new": 0,
        "changed": 0,
        "dropped": 0,
        "carried_over": 0,
        "carry_reason": "",
        "availability_unknown": 0,  # fetched products with no availability signal: excluded
        "retained": 0,  # incremental fetch: previous rows not re-fetched this run, kept as they were
        "state_rows": 0,  # rows the previous state (the base) held for this store
        # Sitemap-drop rule, every incremental store: base rows with a handle in / not in the
        # current full sitemap (0/0 when the sitemap was unavailable), and rows dropped for it.
        "base_rows": 0,
        "base_matched": 0,
        "base_absent": 0,
        "sitemap_dropped": 0,
        "sitemap_note": "not_evaluated",  # applied / the refusal reason / not_evaluated (carried)
        "gender_corrected": 0,
        "gender_ambiguous": 0,
        "gender_ambiguous_hyphenated": 0,
        "texts_embedded": 0,  # rows given fresh MiniLM + CLIP text vectors
        "vectors_reused": 0,  # changed rows whose search_text is identical: vectors reused
    }


def build_incremental(
    feeds: list[FeedStore],
    prev: IndexState,
    prepare: Prepare,
    embedder: Embedder,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> BuildResult:
    """Produce the new index state from ``feeds`` and the previous state ``prev``.

    Stores are processed in slug order and rows embedded in article-id order, so the same inputs
    always embed the same items.
    """
    t0 = clock()
    feed_by_slug = {f.slug: f for f in feeds}
    prev_by_store = prev.by_store()
    slugs = sorted(set(feed_by_slug) | set(prev_by_store))
    out_rows: list[StateRow] = []
    status: dict[str, str] = {}
    stores: list[dict[str, Any]] = []
    corrections: list[dict[str, Any]] = []
    warnings: list[str] = []

    for slug in slugs:
        feed = feed_by_slug.get(slug)
        st_status = feed.status if feed else "not_attempted"
        rep = _empty_store_report(slug, st_status)
        prev_rows = prev_by_store.get(slug, {})
        rep["state_rows"] = len(prev_rows)
        stores.append(rep)
        status[slug] = st_status

        def carry(reason: str) -> None:
            rep["carried_over"] = len(prev_rows)
            rep["kept"] = len(prev_rows)
            rep["carry_reason"] = reason
            out_rows.extend(prev_rows[k] for k in sorted(prev_rows))

        if feed is None or feed.status not in (OK, PARTIAL):
            carry(st_status)
            continue

        products = feed.loader() if feed.loader is not None else feed.products
        items: dict[str, dict[str, Any]] = {}
        for p in products:
            it = item_view(p)
            items.setdefault(it["id"], it)
        rep["fetched"] = len(items)
        rep["availability_unknown"] = sum(
            1 for it in items.values() if not it["availability_known"]
        )
        candidates = {i: it for i, it in items.items() if it["available"] and it["price"]}
        hashes = {i: content_hash(it) for i, it in candidates.items()}
        unchanged = {
            i for i, h in hashes.items() if i in prev_rows and prev_rows[i].content_hash == h
        }
        todo = [
            p
            for p in products
            if str(p.get("id", "")) in candidates and str(p.get("id", "")) not in unchanged
        ]
        del products  # one store's raw JSON at a time: the rest of the build keeps only item views
        prepared = {str(r["article_id"]): _clean_row(r) for r in prepare(slug, todo)}
        del todo
        retained: set[str] = set()
        sitemap_dropped: set[str] = set()
        if feed.incremental:
            sitemap_dropped, note, matched, absent = plan_sitemap_drop(
                prev_rows, feed.sitemap_handles, feed.sitemap_complete
            )
            sitemap_dropped -= set(items)  # a product fetched this run is by definition listed
            rep.update(
                sitemap_note=note,
                base_rows=len(prev_rows),
                base_matched=matched,
                base_absent=absent,
            )
            if note not in (APPLIED, "no_sitemap"):
                msg = (
                    f"{slug}: sitemap drop {'LARGE' if sitemap_dropped else 'REFUSED'} ({note}); "
                    f"{len(sitemap_dropped)} of {len(prev_rows)} base rows dropped"
                )
                warnings.append(msg)
                log.warning(msg)
            # Where the sitemap rule applied it is the verdict on base rows: ``known_ids`` (handles
            # fetched in earlier runs) lags the sitemap and would drop listed products. It stays
            # in force when it is the only check (no usable sitemap) or this run read the whole feed.
            rule_applied = note in (APPLIED, "large_drop")
            use_known = feed.known_ids is not None and (
                feed.known_authoritative or not rule_applied
            )
            # Fetched without any availability signal: neither in nor out of stock is known, so a
            # base row for it is carried, never dropped (run F: 400 rows read as "shrink").
            unknown = {i for i, it in items.items() if not it["availability_known"]}
            retained = {
                i
                for i in prev_rows
                if (i not in items or i in unknown)
                and i not in sitemap_dropped
                and (not use_known or i in feed.known_ids)  # type: ignore[operator]
            }
            rep["retained"] = len(retained)
            rep["sitemap_dropped"] = len(sitemap_dropped)
        else:
            rep["sitemap_note"] = "no_sitemap"  # whole-feed fetch: absent ids drop by themselves
        kept_ids = unchanged | set(prepared) | retained
        # Rows dropped because the full sitemap no longer lists them are verified removals, not a
        # suspicious shrink: they must not trip the guard (mohanlalsons: ~94% of its rows are gone).
        if len(prev_rows) >= SHRINK_GUARD_MIN_PREVIOUS and (
            len(kept_ids) + len(sitemap_dropped) < SHRINK_GUARD_RATIO * len(prev_rows)
        ):
            carry("shrink_guard")
            continue

        # Gender correction on new/changed rows only (stored rows were corrected when built).
        for aid in sorted(prepared):
            row, it = prepared[aid], candidates[aid]
            d = resolve_gender(
                row.get("prod_name"), row.get("gender"), it["product_type"], it["tags"]
            )
            if d.outcome == CORRECTED:
                row["gender"] = d.after
                rep["gender_corrected"] += 1
                corrections.append(
                    {
                        "article_id": aid,
                        "store": slug,
                        "name": row.get("prod_name"),
                        "before": d.before,
                        "after": d.after,
                        "reason": d.reason,
                    }
                )
            elif d.outcome == AMBIGUOUS:
                rep["gender_ambiguous"] += 1
                if d.reason == HYPHENATED_REASON:
                    rep["gender_ambiguous_hyphenated"] += 1

        new_ids = sorted(set(prepared) - set(prev_rows))
        changed_ids = sorted(set(prepared) & set(prev_rows))
        rep.update(
            unchanged=len(unchanged),
            new=len(new_ids),
            changed=len(changed_ids),
            kept=len(kept_ids),
            dropped=len(set(prev_rows) - kept_ids),
        )

        # New rows, and changed rows whose search_text differs from the stored one, get fresh
        # MiniLM + CLIP text vectors; a changed row with identical search_text reuses both.
        def _text(aid: str) -> str:
            return str(prepared[aid].get("search_text") or "")

        def _same_text(aid: str) -> bool:
            old = prev_rows.get(aid)
            return old is not None and str(old.row.get("search_text") or "") == _text(aid)

        ids_to_embed = sorted(a for a in prepared if not _same_text(a))
        text_vecs: dict[str, np.ndarray] = {}
        clip_vecs: dict[str, np.ndarray] = {}
        if ids_to_embed:
            texts = [_text(a) for a in ids_to_embed]
            text_vecs = dict(zip(ids_to_embed, embedder.embed_text(texts), strict=True))
            clip_vecs = dict(zip(ids_to_embed, embedder.embed_clip_text(texts), strict=True))
        rep["texts_embedded"] = len(ids_to_embed)
        rep["vectors_reused"] = len(prepared) - len(ids_to_embed)

        store_rows: dict[str, StateRow] = {}
        for aid in kept_ids:
            if aid in unchanged or aid in retained:
                store_rows[aid] = prev_rows[aid]
                continue
            old = prev_rows.get(aid)
            if aid in text_vecs:
                tv, cv = text_vecs[aid], clip_vecs[aid]
            else:  # search_text unchanged: ``old`` exists by construction of _same_text
                assert old is not None  # noqa: S101 - narrows Optional for mypy
                tv, cv = old.text_vec, old.clip_vec
            store_rows[aid] = StateRow(
                store=slug,
                article_id=aid,
                content_hash=hashes[aid],
                row=prepared[aid],
                text_vec=np.asarray(tv, dtype=np.float32),
                clip_vec=np.asarray(cv, dtype=np.float32),
            )
        out_rows.extend(store_rows[k] for k in sorted(store_rows))

    keys = (
        "fetched",
        "kept",
        "unchanged",
        "new",
        "changed",
        "dropped",
        "carried_over",
        "retained",
        "availability_unknown",
        "state_rows",
        "base_matched",
        "base_absent",
        "sitemap_dropped",
        "gender_corrected",
        "gender_ambiguous",
        "gender_ambiguous_hyphenated",
        "texts_embedded",
        "vectors_reused",
    )
    report: dict[str, Any] = {
        "runtime_s": round(clock() - t0, 3),
        "totals": {k: sum(s[k] for s in stores) for k in keys},
        "carried_over_stores": {s["slug"]: s["carry_reason"] for s in stores if s["carry_reason"]},
        "stores": stores,
        "warnings": warnings,
        "gender_corrections": corrections,
    }
    built_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    # The fetch cursor only advances for stores whose rows were actually taken (not carried over).
    carried = {s["slug"] for s in stores if s["carry_reason"]}
    store_meta = dict(prev.store_meta)
    for f in feeds:
        if f.meta is not None and f.status in (OK, PARTIAL) and f.slug not in carried:
            store_meta[f.slug] = f.meta
    return BuildResult(IndexState(out_rows, status, built_at, store_meta), report)


def to_markdown(report: dict[str, Any]) -> str:
    """Human-readable report: per-store table, totals, carry-overs, first gender corrections."""
    cols = (
        "state_rows",
        "fetched",
        "kept",
        "new",
        "changed",
        "dropped",
        "base_matched",
        "base_absent",
        "sitemap_dropped",
        "availability_unknown",
        "carried_over",
        "retained",
        "gender_corrected",
        "gender_ambiguous",
        "gender_ambiguous_hyphenated",
        "texts_embedded",
        "vectors_reused",
        "sitemap_note",
    )
    lines = [
        "# Incremental build report",
        "",
        f"- runtime_s: {report['runtime_s']}",
        "- totals: " + ", ".join(f"{k}={v}" for k, v in report["totals"].items()),
        "",
        "| store | status | " + " | ".join(cols) + " |",
        "|---|---|" + "---|" * len(cols),
    ]
    for s in report["stores"]:
        lines.append(
            f"| {s['slug']} | {s['status']} | " + " | ".join(str(s[c]) for c in cols) + " |"
        )
    if report["carried_over_stores"]:
        lines += ["", "## Carried over untouched", ""]
        lines += [f"- {k}: {v}" for k, v in report["carried_over_stores"].items()]
    if report.get("warnings"):
        lines += ["", "## Sitemap-drop warnings", ""]
        lines += [f"- {w}" for w in report["warnings"]]
    lines += ["", f"## Gender corrections ({len(report['gender_corrections'])}; first 20)", ""]
    for c in report["gender_corrections"][:20]:
        lines.append(
            f"- {c['store']} {c['article_id']}: {c['before']} -> {c['after']} "
            f"({c['reason']}) {c['name']}"
        )
    return "\n".join(lines) + "\n"


def index_arrays(state: IndexState) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """State -> (catalogue frame, MiniLM text matrix, CLIP text matrix), rows aligned."""
    cat = pd.DataFrame([r.row for r in state.rows])
    if not state.rows:
        return cat, np.zeros((0, 0), np.float32), np.zeros((0, 0), np.float32)
    return (
        cat,
        np.stack([r.text_vec for r in state.rows]),
        np.stack([r.clip_vec for r in state.rows]),
    )
