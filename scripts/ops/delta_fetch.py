"""Resumable, change-driven feed fetch for the incremental build (R3 6e).

Replaces "re-crawl every store every run" (``fetch_pass.py``), which hit HTTP 429 at ~100 requests on
the large stores. Per store, per run, at most ``--pages-per-store`` requests of product data:

* **crawl mode** (no completed crawl in the previous state): ``/products.json?limit=250&page=N``
  from the persisted cursor ``next_page``; ``crawl: complete`` once a short/empty page is seen. A
  60-page budget spreads a 25,000-item store (100 pages) over two runs.
* **delta mode** (previous crawl complete): ``/sitemap.xml`` -> ``sitemap_products_*.xml`` (a few
  requests for the whole store), compared with the handles in the state (``src/refresh/delta.py``):
  only NEW and CHANGED products are fetched, one ``/products/<handle>.json`` each; handles that left
  the sitemap are GONE (dropped by the builder). Unfetched leftovers are picked up next run.

Etiquette is unchanged and comes from ``refresh_feed.StoreFetcher``: the identified User-Agent,
robots.txt, <= 1 request/s per domain (``--min-gap`` may only widen it), 429 honours ``Retry-After``
once when <= 60 s and then STOPS that store for the run (cursor kept, ``partial``), 5xx backoff, no
evasion of any kind (no User-Agent, TLS or IP change).

Store meta (cursor + ``handle -> [id, lastmod]``) is persisted in the state file header
(``state.IndexState.store_meta``); ``--state-in`` supplies the previous one. Output: ``--out`` JSON
summary plus ``--raw-dir/<slug>__p0001.json.gz`` (this run's fetched products), read by
``incremental_build.py``.

    python scripts/ops/delta_fetch.py --out fetch.json --raw-dir raw --only libas,snitch \
        [--state-in prev/index-state.npz] [--pages-per-store 60] [--min-gap 1.0]
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import refresh_feed as rf  # noqa: E402
from fetch_pass import Recorder, request_rate_by_domain  # noqa: E402

from src.config.store_registry import (  # noqa: E402
    FEED_MAX_REQUESTS_PER_SECOND,
    STORE_REGISTRY,
    StoreRecord,
    refreshable_stores,
)
from src.refresh import delta  # noqa: E402
from src.refresh import state as st  # noqa: E402

MIN_GAP_S = 1.0 / FEED_MAX_REQUESTS_PER_SECOND  # etiquette floor; --min-gap may only raise it
DEFAULT_PAGES_PER_STORE = 60
# Per-product requests per store per run (sitemap-driven mode). One product per request makes these
# ~250x more expensive than a feed page, so the budget is separate and larger: 1,500 requests is
# ~25 min at 1 req/s per store.
DEFAULT_PRODUCTS_PER_STORE = 1500
# ASSUMPTION (not verified against the live site; no network from this machine): the page-based
# /products.json pagination ends at about 100 pages x 250 = 25,000 items. Evidence: libas stopped at
# page 99 (429, run 47774869490) and at page ~101 with a non-429 http_error (run 47779081212), both
# at ~25,000 items. A non-429 error with at least this many handles known switches the store to
# sitemap-driven fetching; a transient 5xx there does the same, which is harmless (slower, not wrong).
PAGE_CAP_ITEMS = 24_000
SITEMAP_EMPTY = "sitemap_empty"
SITEMAP_SHRINK = "sitemap_shrink"
SITEMAP_INVALID = "sitemap_invalid"
PARTIAL = "partial"
GONE_GUARD_RATIO = 0.5  # more than this share of known handles gone at once: distrust the sitemap
GONE_GUARD_MIN_KNOWN = 20
_PARTIAL_OK = (rf.RATE_LIMITED, rf.NETWORK_ERROR)  # stops that keep the progress made so far


def _usable(resp: rf.HttpResponse, res: rf.FetchResult, what: str) -> bool:
    """True for a plain 200; otherwise sets the stop reason on ``res`` (same classes as fetch_store)."""
    reason = " ".join(resp.body[:120].split())  # short, single-line: shows up in the fetch table
    if rf.looks_like_challenge(resp):
        res.status, res.detail = rf.CHALLENGE, f"challenge page (HTTP {resp.status}) on {what}: {reason}"
    elif resp.status == 404:
        res.status, res.detail = rf.NOT_SHOPIFY, f"HTTP 404 on {what}: {reason}"
    elif resp.status != 200:
        res.status, res.detail = rf.HTTP_ERROR, f"HTTP {resp.status} on {what}: {reason}"
    else:
        return True
    return False


def _get(fx: rf.StoreFetcher, url: str, res: rf.FetchResult) -> rf.HttpResponse | None:
    """One request through the fetcher's 429/5xx policy; a stop names the URL path it happened on."""
    resp = fx._page(url, res)  # noqa: SLF001 - the 429/5xx policy lives there
    if resp is None and res.detail:
        parts = urlsplit(url)
        res.detail += f" [{parts.path}{'?' + parts.query if parts.query else ''}]"
    return resp


def _handles(meta: dict[str, Any]) -> dict[str, list[str]]:
    return {str(h): [str(v[0]), str(v[1])] for h, v in (meta.get("handles") or {}).items()}


def crawl_store(
    fx: rf.StoreFetcher,
    record: StoreRecord,
    meta: dict[str, Any],
    res: rf.FetchResult,
    max_pages: int,
    products: list[dict],
) -> dict[str, Any]:
    """Fetch up to ``max_pages`` feed pages from the cursor; return the updated meta."""
    handles = _handles(meta)
    page = int(meta.get("next_page") or 1)
    crawl = "partial"
    for _ in range(max_pages):
        url = record.feed_url(page)
        assert url is not None  # noqa: S101 - shopify stores only
        resp = _get(fx, url, res)
        if resp is None or not _usable(resp, res, f"page {page}"):
            break
        try:
            batch = json.loads(resp.body)["products"]
            if not isinstance(batch, list):
                raise TypeError
        except (ValueError, KeyError, TypeError):
            res.status, res.detail = rf.NOT_SHOPIFY, f"not a products.json on page {page}"
            break
        for p in batch:
            if isinstance(p, dict) and p.get("id") is not None:
                products.append(p)
                if p.get("handle"):
                    handles[str(p["handle"])] = [str(p["id"]), str(p.get("updated_at") or "")]
        res.pages += 1
        page += 1
        if len(handles) > rf.MAX_ITEMS:
            res.status, res.detail = rf.CAPPED, f"safety cap: more than {rf.MAX_ITEMS} products"
            break
        if len(batch) < rf.FEED_PAGE_SIZE:  # short or empty page: the feed is exhausted
            crawl = "complete"
            break
    return {"crawl": crawl, "next_page": page, "handles": handles}


def delta_store(
    fx: rf.StoreFetcher,
    record: StoreRecord,
    meta: dict[str, Any],
    res: rf.FetchResult,
    max_requests: int,
    products: list[dict],
    info: dict[str, Any],
) -> dict[str, Any]:
    """Sitemap diff, then fetch up to ``max_requests`` new/changed products; return updated meta."""
    domain = record.domain or ""
    known = _handles(meta)
    resp = _get(fx, f"https://{domain}/sitemap.xml", res)
    if resp is None or not _usable(resp, res, "sitemap.xml"):
        return meta
    sitemap: dict[str, str] = {}
    try:
        for url in delta.parse_sitemap_index(resp.body, domain):
            sub = _get(fx, url, res)
            if sub is None or not _usable(sub, res, "product sitemap"):
                return meta
            sitemap.update(delta.parse_product_sitemap(sub.body))
    except delta.SitemapError as exc:
        res.status, res.detail = SITEMAP_INVALID, str(exc)
        return meta
    if not sitemap and known:  # fail closed: an empty sitemap must never delete a whole store
        res.status, res.detail = SITEMAP_EMPTY, "sitemap lists no products but the state has some"
        return meta
    new, changed, gone = delta.plan_delta(sitemap, known)
    if len(known) >= GONE_GUARD_MIN_KNOWN and len(gone) > GONE_GUARD_RATIO * len(known):
        res.status = SITEMAP_SHRINK
        res.detail = f"{len(gone)} of {len(known)} known products missing from the sitemap"
        return meta
    queue = new + changed
    info.update(new=len(new), changed=len(changed), gone=len(gone))
    handles = dict(known)
    done = 0
    for handle in queue[:max_requests]:
        r = _get(fx, f"https://{domain}/products/{handle}.json", res)
        if r is None:
            break
        done += 1
        if r.status == 404:  # listed but not served: remember the lastmod so it is not retried
            handles[handle] = ["", sitemap[handle]]
            continue
        if not _usable(r, res, f"product {handle}"):
            break
        try:
            prod = json.loads(r.body)["product"]
            pid = prod["id"]
        except (ValueError, KeyError, TypeError):
            res.status, res.detail = rf.NOT_SHOPIFY, f"not a product JSON for {handle}"
            break
        products.append(prod)
        handles[handle] = [str(pid), sitemap[handle]]
    for h in gone:
        handles.pop(h, None)
    info["remaining"] = len(queue) - done
    # Sitemap-driven first crawl (page cap): known ids are not yet authoritative while handles are
    # still queued, so the builder must not drop rows outside the map until the queue is empty.
    still_crawling = meta.get("crawl") == "sitemap" and info["remaining"] > 0
    return {"crawl": "sitemap" if still_crawling else "complete", "next_page": 1, "handles": handles}


def fetch_store(
    fx: rf.StoreFetcher,
    record: StoreRecord,
    meta: dict[str, Any] | None,
    max_pages: int,
    raw_dir: Path | None,
    max_products: int = DEFAULT_PRODUCTS_PER_STORE,
) -> dict[str, Any]:
    """One store, one run. Returns the per-store summary row (``meta`` is None when carried over).

    ``max_pages`` budgets feed pages (crawl mode); ``max_products`` budgets per-product requests
    (delta mode and the sitemap-driven first crawl of a store whose page crawl hit the page cap).
    """
    t0 = time.monotonic()
    res = rf.FetchResult(slug=record.slug, status=rf.OK, fetched_at=fx._now().isoformat())  # noqa: SLF001
    products: list[dict] = []
    info: dict[str, Any] = {}
    new_meta: dict[str, Any] | None = None
    prev = meta or {}
    mode = "delta" if prev.get("crawl") in ("complete", "sitemap") else "crawl"
    if not record.refresh_enabled or record.source_type != "shopify" or not record.domain:
        res.status, res.detail = rf.OPTED_OUT, "refresh_enabled is False or no feed"
    elif fx._check_robots(record, res):  # noqa: SLF001
        if mode == "crawl":
            new_meta = crawl_store(fx, record, prev, res, max_pages, products)
            if (
                res.status in (rf.HTTP_ERROR, rf.NOT_SHOPIFY)
                and new_meta["next_page"] > 1
                and len(new_meta["handles"]) >= PAGE_CAP_ITEMS
            ):  # the page cap (see PAGE_CAP_ITEMS): finish this store from the sitemap instead
                cap_detail = res.detail
                res.status, res.detail = rf.OK, ""
                new_meta = {**new_meta, "crawl": "sitemap"}
                mode = "crawl+sitemap"
                info["page_cap"] = cap_detail
                new_meta = delta_store(fx, record, new_meta, res, max_products, products, info)
                if res.status != rf.OK:
                    res.detail = f"{res.detail}; page cap at: {cap_detail}"
        else:
            new_meta = delta_store(fx, record, prev, res, max_products, products, info)
    if res.status == rf.OK and mode == "crawl" and new_meta and not new_meta["handles"]:
        res.status, res.detail = rf.EMPTY, "feed returned no products"  # never wipe a store on this
    if res.status == rf.OK:
        if mode == "crawl" and new_meta and new_meta["crawl"] != "complete":
            res.status = PARTIAL
            res.detail = f"budget of {max_pages} pages used; next_page={new_meta['next_page']}"
        elif info.get("remaining"):
            res.status = PARTIAL
            res.detail = f"{info['remaining']} new/changed products left for the next run"
            if "page_cap" in info:
                res.detail += f" (page crawl capped: {info['page_cap']})"
    elif (
        (res.status in _PARTIAL_OK or "page_cap" in info) and products and new_meta is not None
    ):  # after a page cap new_meta already holds this run's crawled pages: keep them on any stop
        res.detail += f"; partial progress kept ({len(products)} products)"
        res.status = PARTIAL  # the cursor/handles in new_meta match exactly what was fetched
    elif res.status in _PARTIAL_OK and meta:
        # Stopped before any new progress. The previous cursor stays (partial, not carried over):
        # raw pages restored from an earlier run whose build never finished still get built.
        res.detail += "; no new progress, cursor kept"
        res.status = PARTIAL
        new_meta, products = meta, []
    else:
        new_meta = None  # a stopped store keeps its previous meta: nothing half-written
        products = []
    if raw_dir and products:
        # Numbered after any page file already there (a previous run whose build never finished
        # is restored into the same directory), so nothing is overwritten.
        seq = len(list(raw_dir.glob(f"{record.slug}__p*.json.gz"))) + 1
        (raw_dir / f"{record.slug}__p{seq:04d}.json.gz").write_bytes(
            gzip.compress(json.dumps({"products": products}).encode("utf-8"))
        )
    return {
        "slug": record.slug,
        "domain": record.domain,
        "status": res.status,
        "detail": res.detail,
        "mode": mode,
        "pages": res.pages,
        "requests": res.requests,
        "items": len(products),
        "capped": res.status == rf.CAPPED,
        "meta": new_meta,
        "seconds": round(time.monotonic() - t0, 1),
        **info,
    }


def run(
    slugs: list[str],
    prev_meta: dict[str, dict[str, Any]],
    raw_dir: Path | None = None,
    http_get: rf.HttpGet = rf.urllib_get,
    *,
    pages_per_store: int = DEFAULT_PAGES_PER_STORE,
    products_per_store: int = DEFAULT_PRODUCTS_PER_STORE,
    min_gap_s: float = MIN_GAP_S,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Fetch ``slugs`` sequentially, one budgeted pass; return the summary (with per-store meta)."""
    if min_gap_s < MIN_GAP_S:
        raise ValueError(f"min_gap_s must be >= {MIN_GAP_S} (etiquette: 1 request/s per domain)")
    if pages_per_store < 1:
        raise ValueError("pages_per_store must be >= 1")
    rec = Recorder(http_get, None)  # raw pages are written by fetch_store, one file per store
    fx = rf.StoreFetcher(
        rec,
        throttle=rf.DomainThrottle(1.0 / min_gap_s) if min_gap_s > MIN_GAP_S else None,
        sleep=sleep,
    )
    t0 = time.monotonic()
    stores = []
    for slug in slugs:
        rec.current_slug = slug
        row = fetch_store(
            fx, STORE_REGISTRY[slug], prev_meta.get(slug), pages_per_store, raw_dir, products_per_store
        )
        row["http_429"] = rec.by_slug_status[slug].get("429", 0)
        stores.append(row)
    rates = request_rate_by_domain(rec.log)
    return {
        "mode": "delta_fetch",
        "pages_per_store": pages_per_store,
        "products_per_store": products_per_store,
        "min_gap_s": min_gap_s,
        "stores_attempted": len(stores),
        "outcomes": dict(Counter(s["status"] for s in stores)),
        "requests_total": len(rec.log),
        "http_status_counts": dict(rec.status_counts),
        "items_total": sum(s["items"] for s in stores),
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "rate_by_domain": rates,
        "stores": stores,
    }


def to_markdown(summary: dict[str, Any]) -> str:
    """Per-store table (counts and the stop detail, e.g. ``HTTP 422 on page 101: ...``)."""
    lines = [
        "| store | status | mode | pages | requests | items | new | changed | gone | 429 | seconds | detail |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summary["stores"]:
        detail = str(s.get("detail", "")).replace("|", "/")
        lines.append(
            f"| {s['slug']} | {s['status']} | {s['mode']} | {s['pages']} | {s['requests']} "
            f"| {s['items']} | {s.get('new', '')} | {s.get('changed', '')} | {s.get('gone', '')} "
            f"| {s['http_429']} | {s['seconds']} | {detail} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """CLI entry. Exit 0 even with per-store stops (the build carries them over); 2 on bad input."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--raw-dir", type=Path, default=None)
    ap.add_argument("--only", default="", help="comma-separated slugs (default: all refreshable)")
    ap.add_argument(
        "--state-in",
        type=Path,
        default=None,
        help="previous index-state.npz or fetch-state.json.gz (cursors, handles)",
    )
    ap.add_argument(
        "--state-out",
        type=Path,
        default=None,
        help="fetch-state.json.gz written right after the fetch (default: next to --out)",
    )
    ap.add_argument("--pages-per-store", type=int, default=DEFAULT_PAGES_PER_STORE)
    ap.add_argument("--products-per-store", type=int, default=DEFAULT_PRODUCTS_PER_STORE)
    ap.add_argument("--min-gap", type=float, default=MIN_GAP_S, help="seconds between requests")
    args = ap.parse_args(argv)
    if args.min_gap < MIN_GAP_S or args.pages_per_store < 1 or args.products_per_store < 1:
        print(f"--min-gap must be >= {MIN_GAP_S}; budgets must be >= 1", file=sys.stderr)
        return 2
    slugs = sorted(refreshable_stores())
    if args.only:
        wanted = [s.strip() for s in args.only.split(",") if s.strip()]
        unknown = [s for s in wanted if s not in slugs]
        if unknown:
            print(f"not refreshable / unknown: {unknown}", file=sys.stderr)
            return 2
        slugs = wanted
    try:
        prev_meta = st.read_any_store_meta(args.state_in) if args.state_in else {}
    except st.StateError as exc:
        print(f"refusing to fetch: {exc}", file=sys.stderr)
        return 2
    if args.raw_dir:
        args.raw_dir.mkdir(parents=True, exist_ok=True)
    summary = run(
        slugs,
        prev_meta,
        args.raw_dir,
        pages_per_store=args.pages_per_store,
        products_per_store=args.products_per_store,
        min_gap_s=args.min_gap,
    )
    args.out.write_text(json.dumps(summary), encoding="utf-8")
    # Crawl progress is saved HERE, before any build runs: a failed or cancelled build must never
    # lose cursors. Stores not fetched this run (or stopped without progress) keep their old meta.
    merged = {**prev_meta, **{s["slug"]: s["meta"] for s in summary["stores"] if s["meta"]}}
    st.write_fetch_state(merged, args.state_out or args.out.with_name("fetch-state.json.gz"))
    print(to_markdown(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
