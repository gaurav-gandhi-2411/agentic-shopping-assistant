"""Resumable, change-driven feed fetch for the incremental build (R3 6e).

Replaces "re-crawl every store every run" (``fetch_pass.py``), which hit HTTP 429 at ~100 requests on
the large stores. Per store, per run, at most ``--requests-per-store`` requests IN TOTAL (feed pages,
collection pages, sitemap requests and per-product requests share one budget; default 80):

* **crawl mode** (no completed crawl in the previous state): ``/products.json?limit=250&page=N``
  from the persisted cursor ``next_page``; ``crawl: complete`` once a short/empty page is seen. An
  80-request budget spreads a 25,000-item store (100 pages) over two runs.
* **delta mode** (previous crawl complete): ``/sitemap.xml`` -> ``sitemap_products_*.xml`` (a few
  requests for the whole store), compared with the handles in the state (``src/refresh/delta.py``):
  NEW handles and handles whose sitemap lastmod moved past the stored SITEMAP lastmod baseline are
  fetched, one ``/products/<handle>.js`` each (variant-level ``available``; ``.json`` only as a fail-closed fallback); handles that left the sitemap are GONE (dropped by
  the builder). Unfetched leftovers are picked up next run.

The sitemap is read before anything else, whatever the mode: it decides what the builder may add and
drop (docs/ops/first-gated-rollout.md, section 5.4). A listing read earlier the same UTC day can stand in
for it (``--listing-dir``). The requests of the run's link samples are set aside first.

Etiquette is unchanged and comes from ``refresh_feed.StoreFetcher``: the identified User-Agent,
robots.txt, <= 1 request/s per domain (``--min-gap`` may only widen it), any 429 STOPS that store for
the run (cursor kept, ``partial``) and nothing more is sent to its site, 5xx backoff, no evasion of any kind (no User-Agent, TLS or IP change).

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
import zlib
from collections import Counter
from collections.abc import Callable, Collection
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import refresh_feed as rf  # noqa: E402
from fetch_pass import Recorder, rate_extremes, request_rate_by_domain  # noqa: E402

from src.config.store_registry import (  # noqa: E402
    FEED_MAX_REQUESTS_PER_SECOND,
    STORE_REGISTRY,
    StoreRecord,
    refreshable_stores,
)
from src.refresh import delta  # noqa: E402
from src.refresh import state as st  # noqa: E402

MIN_GAP_S = 1.0 / FEED_MAX_REQUESTS_PER_SECOND  # etiquette floor; --min-gap may only raise it
# ONE shared per-store, per-run request budget: feed pages + collection pages + sitemap requests +
# per-product requests. Evidence (run C, 47794261985): ~115-121 requests/store brought HTTP 429 on 19
# of 37 stores; runs A and B made ~60-61 requests/store with none. Practical burst tolerance is
# ~100 requests/domain, so the default stays well under it. Do not probe for the limit.
# Run F (80 budget, 1.0 s gap): 12 stores answered 429 at request 65-81; run G (22 requests) none.
# 60 keeps clear of the lowest 429 seen (65) for every store without a history of its own.
DEFAULT_REQUESTS_PER_STORE = 60
# Stores that answered HTTP 429 in run F (mohanlalsons: runs D and F) are paced slower by default:
# a gap of 3.0 s and 40 requests per run. Not a measured limit; an explicit --store-override for a
# slug replaces its entry.
SLOW_STORE_GAP_S = 3.0
SLOW_STORE_REQUESTS = 40
SLOW_STORES = (
    "mohanlalsons",
    "5-elements",
    "chappers",
    "fashor",
    "houseofvian",
    "jadeblue",
    "kalpraag",
    "kraftojodhpur",
    "powerlook",
    "silvertraq",
    "sukkhi",
    "thejewelbox",
    "vhaan",
)
# Stores whose override may RAISE the budget above the run's ``requests_per_store``, up to this
# ceiling. libas only (architect decision 2026-12-18): its sitemap alone needs up to 61 requests
# (dry run #2, run 50180006926: 61 requests incl. robots.txt, still partial at 60). Every other
# override can only lower it.
RAISED_BUDGET_STORES: dict[str, int] = {"libas": 70}
DEFAULT_STORE_OVERRIDES: dict[str, tuple[float, int]] = {
    **{s: (SLOW_STORE_GAP_S, SLOW_STORE_REQUESTS) for s in SLOW_STORES},
    "libas": (2.0, 70),
}
# Per-handle (product) requests are capped separately, inside the shared budget above. Run F
# (49211255503, 38 stores, 80-request budget, 1.0 s gap, ~75 per-product requests per store): 12
# stores answered HTTP 429, at request 65 (silvertraq) up to 81, against 1 in run D (<= 81 requests,
# most stores 3-17). No run with <= 40 per-product requests per store has seen a 429. 40 stays 1.6x
# under the lowest 429 seen (65) and the doubled gap halves the rate. Not a measured limit: do not
# probe for one.
DEFAULT_PRODUCT_REQUESTS = 40
# Page mode (bulk ``/products.json?limit=250`` pages, which carry variant ``available``): used for a
# store whose sitemap ``lastmod`` is unusable as a change signal. Run F: 5-elements 1,739 of 1,739
# handles "changed", ishhaara 9,556 of 9,556 (store-wide or daily lastmod): per-handle delta then
# degenerates to a full re-crawl at 40 requests a day. When more than this share of the handles that
# have a stored lastmod moved, the store is ``lastmod_unusable`` and is refreshed in pages.
DEFAULT_LASTMOD_UNUSABLE_RATIO = 0.5
# Backlog trigger: page mode only when its page count is at most this share of the per-handle queue.
# It must save about 20% of the requests to justify rewriting the whole handle map (a Fraction so the
# boundary is exact: 9,000 listed = 36 pages vs backlog 37 stays per-handle, 36 > 29.6).
BACKLOG_PAGE_RATIO = Fraction(4, 5)
LASTMOD_MIN_KNOWN = 20  # fewer handles with a stored lastmod: no verdict (too small to judge)
DEFAULT_MIN_GAP_S = 2.0  # run default; MIN_GAP_S (1.0) stays the etiquette floor
# Collection pass (page-capped stores): stop when each of the last COLL_STALL_PASSES collections
# added fewer than COLL_STALL_MIN_NEW unknown products; the sitemap path picks up the rest.
COLL_STALL_PASSES = 3
COLL_STALL_MIN_NEW = 5
# ASSUMPTION (not verified against the live site; no network from this machine): the page-based
# /products.json pagination ends at about 100 pages x 250 = 25,000 items. Evidence: libas stopped at
# page 99 (429, run 47774869490) and at page ~101 with a non-429 http_error (run 47779081212), both
# at ~25,000 items. A non-429 error with at least this many handles known switches the store to
# sitemap-driven fetching; a transient 5xx there does the same, which is harmless (slower, not wrong).
PAGE_CAP_ITEMS = (
    24_000  # CONFIRMED by run B: HTTP 400 {"errors":"Page * Limit exceeds the 25000 limit."}
)
# Body marker of Shopify's page cap, matched case-sensitively: only a 400 carrying it ends a page
# pass as complete. CONFIRMED by run B: HTTP 400 {"errors":"Page * Limit exceeds the 25000 limit."}
PAGE_CAP_MARKER = "Limit exceeds"
# Collections skipped by the collection crawl (explicit, not a heuristic): both list (nearly) the
# whole catalogue and are capped like /products.json, so they only duplicate the reachable 25,000.
META_COLLECTIONS = frozenset({"all", "frontpage"})
SITEMAP_EMPTY = "sitemap_empty"
# The store's full sitemap handle set of THIS run (written only after a complete read); the builder
# reads it for the partial-store drop rule. A stale file is ignored: the summary row must say
# ``sitemap_complete``.
SITEMAP_FILE = "{slug}__sitemap.json.gz"
SITEMAP_INVALID = "sitemap_invalid"
PARTIAL = "partial"
# Links one store can get from the two samples of a run: 1 of the would-be index, 5 carried rows.
# Their requests are set aside before the fetch starts (rollout doc 5.4, decision 1 of 2026-12-29).
SAMPLE_LINKS = 6
# Stores whose product links redirect to their other host (bare <-> www): 2 requests per link.
# Measured in the rehearsal, run 52312146949.
REDIRECTING_STORES = frozenset(
    {
        "campusshoes",
        "globalrepublic",
        "ishhaara",
        "jadeblue",
        "libas",
        "powerlook",
        "silvertraq",
        "snitch",
        "theamethyststore",
        "thejewelbox",
        "virgio",
    }
)
# stops that keep the progress made so far
_PARTIAL_OK = (rf.RATE_LIMITED, rf.NETWORK_ERROR, rf.BUDGET_USED, rf.BUDGET_USED_5XX)
# of those, the ones that say nothing against the store when NOTHING was fetched: a server error at
# the cap is not one of them (``partial`` counts as fresh in the publish gate)
_PARTIAL_OK_EMPTY = (rf.RATE_LIMITED, rf.NETWORK_ERROR, rf.BUDGET_USED)
# ``mode`` of a store with rows but no saved position: sitemap read first, then the page crawl.
SITEMAP_FIRST = "sitemap+crawl"
# Sitemap answers that only say "no usable sitemap here" (404, or robots.txt disallows it): the page
# crawl may still go ahead. Any other stop (429, another HTTP error such as 401 / 430 / 5xx, challenge,
# network, refused redirect) ends the store's run, as it does for a store with a position.
_SITEMAP_UNUSABLE = (rf.NOT_SHOPIFY, rf.ROBOTS_DISALLOWED)


def _usable(resp: rf.HttpResponse, res: rf.FetchResult, what: str) -> bool:
    """True for a plain 200; otherwise sets the stop reason on ``res`` (same classes as fetch_store)."""
    reason = " ".join(resp.body[:120].split())  # short, single-line: shows up in the fetch table
    if rf.looks_like_challenge(resp):
        res.status, res.detail = (
            rf.CHALLENGE,
            f"challenge page (HTTP {resp.status}) on {what}: {reason}",
        )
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


class Budget:
    """Requests left for one store in one run, counted from ``res.requests`` (so robots.txt,
    429/5xx retries and redirect hops count too). Callers test ``left`` before each request, and
    the fetcher itself refuses to go past the total (``res.request_cap``): a hard cap."""

    def __init__(self, total: int, res: rf.FetchResult) -> None:
        self.total = total
        self._res = res
        res.request_cap = total

    @property
    def used(self) -> int:
        return self._res.requests

    @property
    def left(self) -> int:
        return max(self.total - self.used, 0)


def _handles(meta: dict[str, Any]) -> dict[str, list[str]]:
    """``handle -> [product id, product updated_at, sitemap lastmod]``.

    The two timestamps are different clocks and are kept apart: ``updated_at`` comes from product
    JSON, ``lastmod`` (third slot, "" until a sitemap has been seen) is the sitemap's own baseline.
    States written before the baseline existed have two slots and read back with ``""``. Handles are
    read back in canonical form; of two spellings of one handle the entry with a product id wins.
    """
    out: dict[str, list[str]] = {}
    for h, v in (meta.get("handles") or {}).items():
        entry = [str(v[0]), str(v[1]), str(v[2]) if len(v) > 2 else ""]
        key = delta.canonical_handle(str(h))
        if key not in out or (entry[0] and not out[key][0]):
            out[key] = entry
    return out


def crawl_store(
    fx: rf.StoreFetcher,
    record: StoreRecord,
    meta: dict[str, Any],
    res: rf.FetchResult,
    budget: Budget,
    products: list[dict],
    listed: Collection[str],
) -> dict[str, Any]:
    """Fetch feed pages from the cursor while the budget lasts; return the updated meta.

    ``listed``: the handles of the store's complete sitemap, empty when it was not usable."""
    handles = _handles(meta)
    page = int(meta.get("next_page") or 1)
    crawl = "partial"
    while budget.left > 0:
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
                h = delta.canonical_handle(str(p.get("handle") or ""))
                # Only what the sitemap lists is added to the index, so only that is known from now
                # on: anything else is fetched again as new once the sitemap lists it.
                if h in listed:
                    handles[h] = [str(p["id"]), str(p.get("updated_at") or ""), ""]
        res.pages += 1
        page += 1
        if page > rf.MAX_ITEMS // rf.FEED_PAGE_SIZE:
            res.status, res.detail = rf.CAPPED, f"safety cap: more than {rf.MAX_ITEMS} products"
            break
        if len(batch) < rf.FEED_PAGE_SIZE:  # short or empty page: the feed is exhausted
            crawl = "complete"
            break
    return {"crawl": crawl, "next_page": page, "handles": handles}


def _snippet(text: str, n: int = 100) -> str:
    return " ".join(text[:n].split())


@dataclass
class Listing:
    """What the store's sitemap said in this run. It is read once, before anything else."""

    handles: dict[str, str] | None  # handle -> lastmod; None: not read completely
    diag: dict[str, Any]
    error: str = ""  # why the document could not be trusted


def stored_listing(folder: Path | None, slug: str, now: datetime) -> dict[str, Any] | None:
    """The complete listing an earlier run saved in ``folder``, when this run may still use it: read
    on the same UTC day and less than 24 hours ago (rollout doc 5.4, decision 5 of 2026-12-29)."""
    if folder is None:
        return None
    try:
        saved = json.loads(gzip.decompress((folder / SITEMAP_FILE.format(slug=slug)).read_bytes()))
        read_at = datetime.fromisoformat(saved["read_at"])
        fresh = read_at.date() == now.date() and read_at <= now
        if fresh and saved["children"] and isinstance(saved["handles"], dict) and saved["handles"]:
            return saved
    except (OSError, EOFError, zlib.error, ValueError, KeyError, TypeError):
        pass  # no usable listing: read the sitemap
    return None


def read_listing(
    fx: rf.StoreFetcher,
    record: StoreRecord,
    res: rf.FetchResult,
    budget: Budget,
    info: dict[str, Any],
    saved: dict[str, Any] | None,
) -> Listing:
    """The store's sitemap: ``saved`` when an earlier run of the day left one, else read now.

    ``info`` gets the evidence the builder's drop rule needs (per child: path, verdict, http status,
    parsed, handle count), on every path: a stopped or empty sitemap needs it for the alert too.
    """
    if saved:
        info.update(
            sitemap_children=saved["children"],
            sitemap_complete=True,
            listing_reused=True,
            sitemap_product_count=len(saved["handles"]),
            _listing=saved,
        )
        return Listing(saved["handles"], {})
    read_at = fx._now().isoformat()  # noqa: SLF001
    out = Listing(None, {})
    try:
        out.handles, _ = load_sitemap(fx, record, res, budget, diag=out.diag)
    except delta.SitemapError as exc:
        out.error = info["sitemap_error"] = str(exc)
    info["sitemap_children"] = [
        {k: c.get(k) for k in ("path", "verdict", "status", "parsed", "handles")}
        for c in out.diag.get("children", [])
    ]
    if out.handles:
        info.update(
            sitemap_complete=True,
            sitemap_product_count=len(out.handles),
            _listing={
                "handles": out.handles,
                "read_at": read_at,
                "children": info["sitemap_children"],
            },
        )
    return out


def _settle_cap(res: rf.FetchResult, diag: dict[str, Any]) -> None:
    """A sitemap request stopped by the store's request cap: out of budget, or, when a server error
    could not be retried, a failed sitemap (which alerts, as it does with budget to spare)."""
    if res.status == rf.BUDGET_USED:
        diag["exhausted"] = True
    elif res.status == rf.BUDGET_USED_5XX:
        res.status = rf.HTTP_ERROR


def load_sitemap(
    fx: rf.StoreFetcher,
    record: StoreRecord,
    res: rf.FetchResult,
    budget: Budget,
    *,
    diag: dict[str, Any] | None = None,
) -> tuple[dict[str, str] | None, dict[str, Any]]:
    """``handle -> lastmod`` from sitemap.xml and its product child sitemaps, plus a diagnostics dict
    (statuses, content types, entry counts per type, child verdicts; paths only, no payload).

    Returns ``(None, diag)`` when a request stopped the store (``res`` holds the reason) or the
    budget ran out before every product sitemap was read (``diag["exhausted"]``; a partial map is
    never returned, it would read as mass removal). Raises ``delta.SitemapError`` for an unsafe
    document, one that is cut off or not a sitemap, and for a product sitemap that may not be
    followed (another host, not https): some products were then never seen. Pass ``diag`` to keep
    the evidence when it raises.
    """
    domain = record.domain or ""
    diag = {} if diag is None else diag
    if budget.left < 1:
        diag["exhausted"] = True
        return None, diag
    resp = _get(fx, f"https://{domain}/sitemap.xml", res)
    _settle_cap(res, diag)
    if resp is None or not _usable(resp, res, "sitemap.xml"):
        return None, diag
    diag["index"] = {
        "status": resp.status,
        "content_type": resp.headers.get("content-type", ""),
        "chars": len(resp.body),
        "head": _snippet(resp.body),
        **delta.count_entries(resp.body),
    }
    # Every child is listed up front, fetched or not: a child that was never requested (budget,
    # MAX_SITEMAPS) or never answered 200 stays ``status None`` / ``parsed False`` and the large-drop
    # rule (src/refresh/incremental.py) reads that as an incomplete sitemap.
    delta.require_whole(resp.body, "sitemap.xml", "sitemapindex", "urlset")
    kids = delta.index_children(resp.body, domain)
    diag["children"] = []
    for url, verdict in kids:
        parts = urlsplit(url)
        entry: dict[str, Any] = {
            "path": parts.path,
            "verdict": verdict,
            "status": None,
            "parsed": False,
            "handles": 0,
        }
        if verdict == "foreign_host":
            entry["host"] = parts.hostname or ""
        diag["children"].append(entry)
    for url, verdict in kids:
        if verdict in ("foreign_host", "not_https") and delta.is_product_path(urlsplit(url).path):
            raise delta.SitemapError(f"a product sitemap was not followed ({verdict})")
    sitemap: dict[str, str] = {}
    followed = 0
    for (url, verdict), entry in zip(kids, diag["children"], strict=True):
        if verdict == "ok" and followed < delta.MAX_SITEMAPS:
            if budget.left < 1:
                diag["exhausted"] = True
                return None, diag
            followed += 1
            sub = _get(fx, url, res)
            _settle_cap(res, diag)
            if sub is None:
                return None, diag
            entry["status"] = sub.status  # recorded even when the answer is not usable
            if not _usable(sub, res, "product sitemap"):
                return None, diag
            entry.update(
                content_type=sub.headers.get("content-type", ""),
                chars=len(sub.body),
                **delta.count_entries(sub.body),
            )
            delta.require_whole(sub.body, "a product sitemap", "urlset")
            got = delta.parse_product_sitemap(sub.body)
            entry.update(parsed=True, handles=len(got))
            sitemap.update(got)
    if not diag["children"] and diag["index"].get("product_url"):
        # sitemap.xml is itself the product list (a <urlset>, no index; virgio, run D)
        got = delta.parse_product_sitemap(resp.body)
        sitemap.update(got)
        diag["children"].append(
            {
                "path": "/sitemap.xml",
                "verdict": "ok",
                "status": resp.status,
                "parsed": True,
                "handles": len(got),
            }
        )
    return sitemap, diag


def robots_diag(fx: rf.StoreFetcher, record: StoreRecord, diag: dict[str, Any]) -> None:
    """Adds whether robots.txt, as read at the start of the run, disallows sitemap.xml and each
    child sitemap (only on the empty-sitemap path)."""
    parser = fx._robots.get(record.domain or "")  # noqa: SLF001
    if parser is None:
        diag["robots"] = {"status": None}
        return
    paths = ["/sitemap.xml", *[c["path"] for c in diag.get("children", [])]]
    diag["robots"] = {
        "status": 200,
        "disallowed": [
            p for p in paths if not parser.can_fetch(rf.ROBOTS_TOKEN, f"https://{record.domain}{p}")
        ],
        "sitemap_directives": [
            urlsplit(s).path
            for s in (parser.site_maps() or [])  # paths only
        ],
    }


def diag_summary(diag: dict[str, Any]) -> str:
    """One line for the fetch table: what the sitemap and its children looked like."""
    idx = diag.get("index", {})
    kids = diag.get("children", [])
    verdicts: dict[str, int] = {}
    for c in kids:
        verdicts[c["verdict"]] = verdicts.get(c["verdict"], 0) + 1
    followed = [
        f"{c['path']} HTTP {c['status']} urls={c['url']} products={c['product_url']}"
        for c in kids
        if c.get("status") is not None
    ]
    robots = diag.get("robots", {})
    return (
        f"index HTTP {idx.get('status')} {idx.get('content_type')!r} sitemaps={idx.get('sitemap')} "
        f"urls={idx.get('url')}; children {verdicts or 'none'}; followed {followed or 'none'}; "
        f"robots disallows {robots.get('disallowed', robots.get('status'))}"
    )


def _minor_to_decimal(v: Any) -> str | None:
    """``/products/<h>.js`` prices are integers in minor units (cents/paise): 129900 -> '1299.00'.
    A string with a decimal point is taken as already decimal. Anything else is None."""
    try:
        if isinstance(v, bool):
            return None
        if isinstance(v, int):
            return f"{Decimal(v) / 100:.2f}"
        if isinstance(v, str) and v.strip():
            d = Decimal(v.strip())
            return f"{d:.2f}" if "." in v else f"{d / 100:.2f}"
    except InvalidOperation:
        return None
    return None


def parse_js_product(body: str) -> dict[str, Any] | None:
    """A ``/products/<handle>.js`` body mapped into the ``/products.json`` product shape the build
    expects (``body_html``, ``product_type``, decimal ``price``, ``images[].src``), or None when the
    body is not a product object (HTML, a list, no id/variants).

    ASSUMPTION, unverified against a live store (no fetch from this machine): the storefront ``.js``
    endpoint returns the product at top level with ``description``, ``type``, integer minor-unit
    prices, per-variant boolean ``available`` and ``images`` as URL strings (often ``//cdn...``).
    A variant WITHOUT an ``available`` key keeps none, so the builder treats the product as
    availability-unknown and excludes it (fail closed); availability is never assumed.
    """
    try:
        js = json.loads(body)
    except ValueError:
        return None
    if not isinstance(js, dict) or "id" not in js or not isinstance(js.get("variants"), list):
        return None
    variants: list[dict[str, Any]] = []
    for v in js["variants"]:
        if not isinstance(v, dict):
            continue
        nv: dict[str, Any] = {"id": v.get("id"), "price": _minor_to_decimal(v.get("price"))}
        if isinstance(v.get("available"), bool):
            nv["available"] = v["available"]
        variants.append(nv)
    images = []
    for img in js.get("images") or []:
        src = img.get("src") if isinstance(img, dict) else img
        if isinstance(src, str) and src:
            images.append({"src": "https:" + src if src.startswith("//") else src})
    return {
        "id": js["id"],
        "title": js.get("title") or "",
        "handle": js.get("handle") or "",
        "vendor": js.get("vendor") or "",
        "product_type": js.get("type") or "",
        "body_html": js.get("description") or "",
        "tags": js.get("tags") or [],
        "updated_at": "",  # the .js shape carries no updated_at
        "variants": variants,
        "images": images,
    }


def page_refresh(
    fx: rf.StoreFetcher,
    record: StoreRecord,
    handles: dict[str, list[str]],
    sitemap: dict[str, str],
    gone: list[str],
    start_page: int,
    res: rf.FetchResult,
    budget: Budget,
    products: list[dict],
    info: dict[str, Any],
) -> dict[str, Any]:
    """Refresh a ``lastmod_unusable`` store from bulk feed pages, from ``start_page``.

    Every product of a page is appended (the builder's content hash decides what changed) and its
    handle entry is rewritten with the id, ``updated_at`` and the CURRENT sitemap lastmod. The pass
    is complete when a short or empty page ends the feed, or on HTTP 400 past page 1 whose body
    carries ``PAGE_CAP_MARKER`` (Shopify's page cap: the end of pages, never retried; any other
    400 is an http_error and leaves the pass partial). A pass that runs out of budget or is
    stopped (429, error) keeps its progress and persists ``page_mode`` + ``page_next`` so the next
    run resumes there instead of falling back to per-handle fetches. On a complete pass the handle
    map is rebuilt: sitemap handles the pages did not list are recorded without an id.
    """
    page = start_page
    seen: set[str] = set()
    complete = False
    pages_this_run = 0
    while budget.left > 0:
        url = record.feed_url(page)
        assert url is not None  # noqa: S101 - shopify stores only
        resp = _get(fx, url, res)
        if resp is None:
            break
        if resp.status == 400 and page > 1 and PAGE_CAP_MARKER in resp.body:
            # the known page cap: end of pages, not an error. Any other 400 (WAF, bad request)
            # falls through to _usable -> http_error and leaves the pass partial
            info["page_cap"] = f"HTTP 400 on page {page}"
            complete = True
            break
        if not _usable(resp, res, f"page {page}"):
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
                h = delta.canonical_handle(str(p.get("handle") or ""))
                if h in sitemap:  # see crawl_store
                    seen.add(h)
                    handles[h] = [str(p["id"]), str(p.get("updated_at") or ""), sitemap[h]]
        res.pages += 1
        pages_this_run += 1
        page += 1
        if len(batch) < rf.FEED_PAGE_SIZE:
            complete = True
            break
    info["pages_fetched"] = pages_this_run
    info["page_mode"] = "complete" if complete else "partial"
    for h in gone:
        handles.pop(h, None)
    if complete:
        for h, lm in sitemap.items():
            if h not in seen:  # listed but not served by the feed: remember it, no id
                handles[h] = ["", "", lm]
        info["remaining"] = 0
        return {"crawl": "complete", "next_page": 1, "handles": handles}
    left = max(len(sitemap) - len(seen), 1)
    info["remaining"] = max(-(-left // rf.FEED_PAGE_SIZE), 1)  # pages still to fetch (estimate)
    return {
        "crawl": "complete",
        "next_page": 1,
        "handles": handles,
        "page_mode": True,
        "page_next": page,
    }


def delta_store(
    fx: rf.StoreFetcher,
    record: StoreRecord,
    meta: dict[str, Any],
    res: rf.FetchResult,
    budget: Budget,
    products: list[dict],
    info: dict[str, Any],
    listing: Listing,
    *,
    collections_first: bool = False,
    product_cap: int = DEFAULT_PRODUCT_REQUESTS,
    lastmod_ratio: float = DEFAULT_LASTMOD_UNUSABLE_RATIO,
) -> dict[str, Any]:
    """Sitemap diff, then fetch new/changed products while the shared budget lasts; return meta.

    ``changed`` = sitemap lastmod later than the stored SITEMAP lastmod (third slot of the handle
    entry), never compared with product ``updated_at``. A known handle without a stored lastmod just
    gets one recorded (``baseline``) and is not refetched. With ``collections_first`` (a store whose
    ``/products.json`` pages are capped) the budget left after the sitemap goes to a collection pass
    first, and only handles still unknown after it cost one product request each (last resort).
    """
    domain = record.domain or ""
    known = _handles(meta)
    if meta.get("crawl") == "collections" or meta.get("via") == "collections":
        # Read without a usable sitemap, so the builder added none of them: still new to it.
        known = {h: v for h, v in known.items() if v[2]}
    sitemap, diag = listing.handles, listing.diag
    if sitemap is None:  # a request stopped the store (res holds the reason) or the budget ran out
        if diag.get("exhausted"):
            res.status = PARTIAL
            res.detail = (
                f"request budget of {budget.total} used before the sitemap was fully read "
                f"(it needs up to {1 + delta.MAX_SITEMAPS} requests); nothing changed"
            )
        elif listing.error:
            res.status, res.detail = SITEMAP_INVALID, listing.error
        elif res.status in (rf.OK, rf.NOT_SHOPIFY) and "index" not in diag:
            # HTTP 404: the store has no sitemap any more. Without the alert it would be carried,
            # unrefreshed, for ever and nobody would know.
            res.status = SITEMAP_INVALID
            res.detail = info["sitemap_error"] = res.detail or info.get("sitemap_first", "")
        elif diag.get("children"):  # a child stopped the run: the store may stay partial
            if res.status == rf.OK:  # cleared for the page crawl, which ended at the page cap
                res.status, res.detail = SITEMAP_INVALID, info.get("sitemap_first", "")
            info["sitemap_error"] = res.detail
        return meta
    if not sitemap and (known or collections_first):  # fail closed: never delete a whole store
        robots_diag(fx, record, diag)
        info["sitemap_diag"] = diag
        res.status = SITEMAP_EMPTY
        res.detail = "sitemap lists no products but the state has some: " + diag_summary(diag)
        return meta
    new, changed, gone, baseline = delta.plan_delta(sitemap, known)
    info.update(
        new=len(new),
        changed=len(changed),
        gone=len(gone),
        baseline=len(baseline),
        sitemap_product_count=len(sitemap),
    )
    handles = dict(known)
    for h in baseline:  # record the sitemap's own clock; nothing is refetched for it
        handles[h] = [handles[h][0], handles[h][1], sitemap[h]]
    # Is the sitemap lastmod a usable change signal? Share of handles with a stored lastmod that
    # moved. Above ``lastmod_ratio`` (or while a page pass is resuming) refresh in bulk pages.
    # Second trigger, backlog: when ceil(listed / page size) <= BACKLOG_PAGE_RATIO x the per-handle
    # queue (new + changed), bulk pages are clearly cheaper whatever the lastmod says (virgio: ~846
    # handles vs ~14 pages). The same guards as above keep page mode possible at all.
    backlog = len(new) + len(changed)
    pages_needed = -(-len(sitemap) // rf.FEED_PAGE_SIZE)  # ceil: the trigger's page count
    # Exact (Fraction), no floats; an empty queue never pages (0 <= 0.8 x 0 would say yes).
    backlog_pages_win = backlog > 0 and pages_needed <= BACKLOG_PAGE_RATIO * backlog
    # A page pass ends only on a short page, so an exact multiple costs one extra (empty) request.
    est_page_requests = len(sitemap) // rf.FEED_PAGE_SIZE + 1
    if not collections_first and len(sitemap) <= PAGE_CAP_ITEMS:
        stored = sum(1 for h in known if h in sitemap and len(known[h]) > 2 and known[h][2])
        ratio = len(changed) / stored if stored else 0.0
        info["lastmod_moved_ratio"] = round(ratio, 3)
        resuming = bool(meta.get("page_mode"))
        reason = ""
        if resuming:
            reason = "resuming"
        elif stored >= LASTMOD_MIN_KNOWN and ratio > lastmod_ratio:
            reason = "lastmod_unusable"
        elif backlog_pages_win:
            reason = "backlog"
        if reason:
            if reason != "backlog":
                info["lastmod_unusable"] = True
            info.update(page_mode_reason=reason, backlog=backlog, pages_needed=pages_needed)
            info["est_page_requests"] = est_page_requests
            if reason != "resuming":  # a resumed pass has no meaningful backlog left to compare
                info["est_requests_saved"] = backlog - est_page_requests  # estimate; signed
            start = int(meta.get("page_next") or 1) if resuming else 1
            return page_refresh(
                fx, record, handles, sitemap, gone, start, res, budget, products, info
            )
    elif backlog_pages_win:  # the backlog rule would apply but page mode is not possible here
        info["backlog_rule_skipped"] = (
            "collections_first"
            if collections_first
            else f"sitemap > PAGE_CAP_ITEMS ({PAGE_CAP_ITEMS})"
        )
        info.update(backlog=backlog, pages_needed=pages_needed)
    out: dict[str, Any] = {}
    coll_done = bool(meta.get("coll_done"))
    if collections_first and new and not coll_done and budget.left > 0:
        sub = collections_store(
            fx,
            record,
            {"handles": handles, "coll": meta.get("coll")},
            res,
            budget,
            products,
            info,
            sitemap=sitemap,
        )
        handles = sub["handles"]
        coll_done = bool(info.get("coll_done"))
        if sub.get("coll"):
            out["coll"] = sub["coll"]
        if res.status != rf.OK:  # a stop mid-pass: keep what the pass fetched, queue nothing more
            return {"crawl": "sitemap", "next_page": 1, "handles": handles, **out}
        new = [h for h in new if h not in handles]  # the collection pass found these
    # Page-capped store: products no page can reach cost one request each, so held ones come first.
    queue = changed + new if collections_first else new + changed
    done = 0
    p0 = res.requests  # per-handle requests are capped apart from the shared budget (product_cap)
    availability_unknown = 0

    def room() -> bool:
        return budget.left >= 1 and res.requests - p0 < product_cap

    for handle in queue:
        if not room():
            break
        # ``.js`` carries variant-level ``available``; ``.json`` (single product) does not.
        r = _get(fx, f"https://{domain}/products/{delta.handle_path(handle)}.js", res)
        if r is None:
            break
        done += 1
        if r.status == 404:  # listed but not served: remember the lastmod so it is not retried
            handles[handle] = ["", "", sitemap[handle]]
            continue
        prod = parse_js_product(r.body) if r.status == 200 else None
        if prod is not None:
            products.append(prod)
            handles[handle] = [str(prod["id"]), "", sitemap[handle]]
            continue
        if not _usable(r, res, f"product {handle}"):
            break
        # A plain 200 that is not a product object: fall back to ``.json``. Its variants carry NO
        # availability, so the builder excludes the row (counted as availability_unknown) and the
        # handle is NOT recorded: it is retried next run, never assumed available.
        if not room():
            done -= 1  # not processed: stays queued
            break
        r2 = _get(fx, f"https://{domain}/products/{delta.handle_path(handle)}.json", res)
        if r2 is None:
            break
        if r2.status == 404:
            handles[handle] = ["", "", sitemap[handle]]
            continue
        if not _usable(r2, res, f"product {handle}"):
            break
        try:
            prod = json.loads(r2.body)["product"]
            prod["id"]  # noqa: B018 - validates the shape
        except (ValueError, KeyError, TypeError):
            res.status, res.detail = rf.NOT_SHOPIFY, f"not a product JSON for {handle}"
            break
        products.append(prod)
        availability_unknown += 1
    info["availability_unknown_fetched"] = availability_unknown
    for h in gone:
        handles.pop(h, None)
    info["remaining"] = len(queue) - done
    info["product_requests"] = done
    # Sitemap-driven first crawl (page cap): the crawl is not "complete" while handles are still
    # queued (the builder never drops rows from known ids; only a complete sitemap drops).
    unfinished = meta.get("crawl") in ("sitemap", "collections") or meta.get("via") == "collections"
    still_crawling = unfinished and info["remaining"] > 0
    if still_crawling:
        return {
            "crawl": "sitemap",
            "next_page": 1,
            "handles": handles,
            "coll_done": coll_done,
            **out,
        }
    return {"crawl": "complete", "next_page": 1, "handles": handles}


def crawl_may_follow(listing: Listing, res: rf.FetchResult, info: dict[str, Any]) -> bool:
    """Whether the page crawl may go ahead after the sitemap was read.

    A missing, invalid, cut-off or empty sitemap is noted in ``info["sitemap_first"]`` and clears the
    status, so the crawl goes ahead: it updates held rows; the builder adds and drops nothing and
    raises an alert. False leaves the stop reason on ``res``.
    """
    if listing.handles:
        info["sitemap_first"] = "complete"
        return True
    if listing.diag.get("exhausted"):
        res.status, res.detail = rf.BUDGET_USED, "the sitemap was not fully read"
        return False
    if res.status not in (rf.OK, *_SITEMAP_UNUSABLE):
        return False
    why = f"invalid ({listing.error})" if listing.error else ""
    info["sitemap_first"] = why or res.detail or "lists no products"
    res.status, res.detail = rf.OK, ""
    return True


def collections_store(
    fx: rf.StoreFetcher,
    record: StoreRecord,
    meta: dict[str, Any],
    res: rf.FetchResult,
    budget: Budget,
    products: list[dict],
    info: dict[str, Any],
    *,
    sitemap: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Collection-based crawl for a store whose ``/products.json`` pages are capped.

    Every collection is itself paginated and each stays under the 25,000-item cap. Discovery:
    ``/collections.json?limit=250&page=N``; the collections are then sorted by ``products_count``
    descending (zero-count ones skipped) and read page by page via
    ``/collections/<handle>/products.json``. Products are deduplicated by handle against the
    persisted map. Requests (discovery pages included) come out of the shared ``budget``; the cursor
    (``coll``: names, idx, page, ...) persists. Nothing is ever marked gone here: a product outside
    every collection must not be dropped.

    Without ``sitemap`` (no other way to find products) a known product is re-emitted when its
    ``updated_at`` is later. With a ``sitemap`` only handles listed in it and still unknown are
    emitted (changes are the sitemap's job), their lastmod slot is filled from it, and the pass
    stops once the last ``COLL_STALL_PASSES`` collections each added fewer than
    ``COLL_STALL_MIN_NEW`` unknown products (the sitemap path takes over). ``info["coll_done"]`` is
    set when the pass finished or stalled.
    """
    domain = record.domain or ""
    handles = _handles(meta)
    coll = dict(meta.get("coll") or {})
    names: list[str] = list(coll.get("names") or [])
    counts: dict[str, int] = {str(k): int(v) for k, v in (coll.get("counts") or {}).items()}
    yields: list[int] = [int(v) for v in (coll.get("yields") or [])][-COLL_STALL_PASSES:]
    cur_added = int(coll.get("cur_added") or 0)
    disc_done = bool(coll.get("disc_done", False))
    disc_page = int(coll.get("disc_page") or 1)
    idx = int(coll.get("idx") or 0)
    page = int(coll.get("page") or 1)
    stopped = False
    stalled = False
    while not disc_done and budget.left > 0 and not stopped:
        resp = _get(fx, f"https://{domain}/collections.json?limit=250&page={disc_page}", res)
        if resp is None or not _usable(resp, res, f"collections page {disc_page}"):
            stopped = True
            break
        res.pages += 1
        try:
            cols = json.loads(resp.body)["collections"]
            if not isinstance(cols, list):
                raise TypeError
        except (ValueError, KeyError, TypeError):
            res.status, res.detail = rf.NOT_SHOPIFY, f"not a collections.json on page {disc_page}"
            stopped = True
            break
        for c in cols:
            h = str(c.get("handle") or "") if isinstance(c, dict) else ""
            if (
                h
                and h not in counts
                and h not in META_COLLECTIONS
                and delta.HANDLE_RE.fullmatch(h)
                and c.get("products_count", 1) != 0
            ):
                try:
                    counts[h] = max(1, int(c.get("products_count", 1)))  # -1 would be refused later
                except (TypeError, ValueError, OverflowError):
                    counts[h] = 1  # count unknown: still read, sorted after the known big ones
        disc_page += 1
        if len(cols) < rf.FEED_PAGE_SIZE:
            disc_done = True
    if disc_done and counts:
        # Biggest collections first (most unknown products per request); stable on discovery order.
        names = sorted(counts, key=lambda n: -counts[n])
        counts = {}
    while disc_done and idx < len(names) and budget.left > 0 and not stopped and not stalled:
        if sitemap is not None and len(yields) >= COLL_STALL_PASSES:
            if all(y < COLL_STALL_MIN_NEW for y in yields[-COLL_STALL_PASSES:]):
                stalled = True
                break
        resp = _get(
            fx,
            f"https://{domain}/collections/{names[idx]}/products.json?limit={rf.FEED_PAGE_SIZE}&page={page}",
            res,
        )
        if resp is None:
            stopped = True
            break
        if resp.status == 404 or (resp.status == 400 and page > 1):
            # a vanished collection, or this collection's own page cap: move on to the next one
            yields = [*yields, cur_added][-COLL_STALL_PASSES:]
            idx, page, cur_added = idx + 1, 1, 0
            continue
        if not _usable(resp, res, f"collection {names[idx]} page {page}"):
            stopped = True
            break
        try:
            batch = json.loads(resp.body)["products"]
            if not isinstance(batch, list):
                raise TypeError
        except (ValueError, KeyError, TypeError):
            res.status, res.detail = (
                rf.NOT_SHOPIFY,
                f"not a collection feed: {names[idx]} page {page}",
            )
            stopped = True
            break
        res.pages += 1
        for p in batch:
            if not isinstance(p, dict) or p.get("id") is None or not p.get("handle"):
                continue
            handle = delta.canonical_handle(str(p["handle"]))
            updated = str(p.get("updated_at") or "")
            old = handles.get(handle)
            if sitemap is not None:
                if old is None and handle in sitemap:  # only what the sitemap lists is tracked
                    products.append(p)
                    handles[handle] = [str(p["id"]), updated, sitemap[handle]]
                    cur_added += 1
            elif old is None or delta.is_newer(updated, old[1]):
                products.append(p)
                handles[handle] = [str(p["id"]), updated, old[2] if old else ""]
                cur_added += old is None
        if len(batch) < rf.FEED_PAGE_SIZE:
            yields = [*yields, cur_added][-COLL_STALL_PASSES:]
            idx, page, cur_added = idx + 1, 1, 0
        else:
            page += 1
    done = disc_done and idx >= len(names)
    info.update(collections=len(names), collection_idx=idx)
    if stalled or (done and not stopped):
        info["coll_done"] = True
    if stalled:
        info["coll_stalled"] = (
            f"last {COLL_STALL_PASSES} collections each added < {COLL_STALL_MIN_NEW}"
        )
    if done and not stopped:
        # Pass finished: the next run starts a fresh pass (new collections are re-discovered).
        return {"crawl": "complete", "via": "collections", "next_page": 1, "handles": handles}
    state = {
        "names": names,
        "counts": counts,
        "disc_done": disc_done,
        "disc_page": disc_page,
        "idx": idx,
        "page": page,
        "yields": yields,
        "cur_added": cur_added,
    }
    return {
        "crawl": "collections",
        "via": "collections",
        "next_page": 1,
        "handles": handles,
        "coll": state,
    }


def fetch_store(
    fx: rf.StoreFetcher,
    record: StoreRecord,
    meta: dict[str, Any] | None,
    requests: int,
    raw_dir: Path | None,
    product_requests: int = DEFAULT_PRODUCT_REQUESTS,
    lastmod_ratio: float = DEFAULT_LASTMOD_UNUSABLE_RATIO,
    *,
    saved_listing: dict[str, Any] | None = None,
    listing_only: bool = False,
) -> dict[str, Any]:
    """One store, one run. Returns the per-store summary row (``meta`` is None when carried over).

    ``requests`` is the ONE per-store budget of the run, shared by feed pages, collection pages,
    sitemap requests, per-product requests and robots.txt (``Budget``).
    The sitemap comes first, whatever the store's position, unless ``saved_listing`` (see
    ``stored_listing``) stands in for it. ``listing_only`` (evidence-only runs) stops after it.
    """
    t0 = time.monotonic()
    res = rf.FetchResult(slug=record.slug, status=rf.OK, fetched_at=fx._now().isoformat())  # noqa: SLF001
    products: list[dict] = []
    info: dict[str, Any] = {}
    new_meta: dict[str, Any] | None = None
    prev = meta or {}
    kind = prev.get("crawl")
    if kind == "collections" or (kind == "complete" and prev.get("via") == "collections"):
        # Run D: libas entered collection mode under the old strict host rule and never looked at
        # its sitemap again (16,328 re-fetched items for +623 handles). Try the sitemap first
        # every run; it falls back to collections only when it yields nothing.
        kind, mode = "sitemap", "delta"
    elif kind in ("complete", "sitemap"):
        mode = "delta"
    else:
        mode = SITEMAP_FIRST
    crawling = mode == SITEMAP_FIRST
    if not record.refresh_enabled or record.source_type != "shopify" or not record.domain:
        res.status, res.detail = rf.OPTED_OUT, "refresh_enabled is False or no feed"
    elif (budget := Budget(requests, res)) and fx._check_robots(record, res):  # noqa: SLF001
        listing = read_listing(fx, record, res, budget, info, saved_listing)
        if listing_only:
            mode, crawling = "listing", False
            if res.status == rf.OK:
                res.status = PARTIAL if listing.handles else SITEMAP_INVALID
                res.detail = "listing only" if listing.handles else listing.error or "no products"
        elif crawling and not crawl_may_follow(listing, res, info):
            pass  # stopped inside the sitemap: no page request, no position saved
        elif crawling:
            new_meta = crawl_store(fx, record, prev, res, budget, products, listing.handles or {})
            if (
                res.status in (rf.HTTP_ERROR, rf.NOT_SHOPIFY)
                and new_meta["next_page"] > 1
                and (new_meta["next_page"] - 1) * rf.FEED_PAGE_SIZE >= PAGE_CAP_ITEMS
            ):  # the page cap (see PAGE_CAP_ITEMS): finish this store from the sitemap instead
                cap_detail = res.detail
                res.status, res.detail = rf.OK, ""
                new_meta = {**new_meta, "crawl": "sitemap"}
                mode, crawling = "crawl+sitemap", False
                info["page_cap"] = cap_detail
                new_meta = delta_store(
                    fx,
                    record,
                    new_meta,
                    res,
                    budget,
                    products,
                    info,
                    listing,
                    collections_first=True,
                    product_cap=product_requests,
                    lastmod_ratio=lastmod_ratio,
                )
                if (
                    res.status == SITEMAP_EMPTY
                ):  # no product in the sitemap: use collections instead
                    res.status, res.detail = rf.OK, ""
                    mode = "crawl+collections"
                    new_meta = collections_store(fx, record, new_meta, res, budget, products, info)
                if res.status != rf.OK:
                    res.detail = f"{res.detail}; page cap at: {cap_detail}"
        elif mode == "delta":
            new_meta = delta_store(
                fx,
                record,
                prev,
                res,
                budget,
                products,
                info,
                listing,
                collections_first=kind == "sitemap",
                product_cap=product_requests,
                lastmod_ratio=lastmod_ratio,
            )
            if (
                res.status == SITEMAP_EMPTY and kind == "sitemap"
            ):  # fallback store, sitemap unusable
                res.status, res.detail = rf.OK, ""
                mode = "delta+collections"
                info["fallback"] = True
                new_meta = collections_store(fx, record, prev, res, budget, products, info)
        else:
            new_meta = collections_store(fx, record, prev, res, budget, products, info)
    nothing = new_meta is not None and not new_meta["handles"] and not products
    if res.status == rf.OK and crawling and res.pages and nothing:
        res.status, res.detail = rf.EMPTY, "feed returned no products"  # never wipe a store on this
    if res.status == rf.OK:
        if crawling and new_meta and new_meta["crawl"] != "complete":
            res.status = PARTIAL
            res.detail = f"budget of {requests} requests used; next_page={new_meta['next_page']}"
        elif new_meta and new_meta.get("crawl") == "collections":
            res.status = PARTIAL
            res.detail = (
                f"collection crawl: collection {info.get('collection_idx')} of "
                f"{info.get('collections')} (budget of {requests} requests)"
            )
            if "page_cap" in info:
                res.detail += f"; page crawl capped: {info['page_cap']}"
        elif info.get("remaining"):
            res.status = PARTIAL
            res.detail = f"{info['remaining']} new/changed products left for the next run"
            if "page_cap" in info:
                res.detail += f" (page crawl capped: {info['page_cap']})"
    elif (
        (res.status in _PARTIAL_OK or "page_cap" in info or "fallback" in info)
        and products
        and new_meta is not None
    ):  # after a page cap new_meta already holds this run's crawled pages: keep them on any stop
        res.detail += f"; partial progress kept ({len(products)} products)"
        res.status = PARTIAL  # the cursor/handles in new_meta match exactly what was fetched
    elif res.status in _PARTIAL_OK_EMPTY and meta:
        # Stopped before any new progress. The previous cursor stays (partial, not carried over):
        # raw pages restored from an earlier run whose build never finished still get built.
        res.detail += "; no new progress, cursor kept"
        res.status = PARTIAL
        new_meta, products = meta, []
    elif res.status in _PARTIAL_OK_EMPTY and info.get("sitemap_first") == "complete" and new_meta:
        # Stopped before the first page, after a complete sitemap: its drops stand, as they do for a
        # store with a position that stops right after its sitemap (the branch above).
        res.detail += "; sitemap read completely, no page fetched"
        res.status = PARTIAL
    else:
        new_meta = None  # a stopped store keeps its previous meta: nothing half-written
        products = []
        if res.status == rf.BUDGET_USED:  # our own cap, not a failure of the store
            res.status, res.detail = PARTIAL, f"request budget of {requests} used: {res.detail}"
        elif res.status == rf.BUDGET_USED_5XX:  # nothing fetched and the store was failing
            res.status = rf.HTTP_ERROR
    if info.get("sitemap_first", "complete") != "complete":
        note = f"sitemap not usable, nothing dropped: {info['sitemap_first']}"
        res.detail = f"{res.detail}; {note}" if res.detail else note
    found = info.pop("_listing", None)
    if raw_dir and found is not None:
        (raw_dir / SITEMAP_FILE.format(slug=record.slug)).write_bytes(
            gzip.compress(json.dumps(found).encode("utf-8"))
        )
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
        "robots_txt": {
            h: t
            for h, t in fx.robots_txt.items()
            if rf.site_key(h) == rf.site_key(record.domain or "")
        },
        **info,
    }


def run(
    slugs: list[str],
    prev_meta: dict[str, dict[str, Any]],
    raw_dir: Path | None = None,
    http_get: rf.HttpGet = rf.urllib_get,
    *,
    requests_per_store: int = DEFAULT_REQUESTS_PER_STORE,
    min_gap_s: float = DEFAULT_MIN_GAP_S,
    sleep: Callable[[float], None] = time.sleep,
    product_requests_per_store: int = DEFAULT_PRODUCT_REQUESTS,
    lastmod_ratio: float = DEFAULT_LASTMOD_UNUSABLE_RATIO,
    store_overrides: dict[str, tuple[float, int]] | None = None,
    sample_links: int = 0,
    listing_dir: Path | None = None,
    listing_only: bool = False,
) -> dict[str, Any]:
    """Fetch ``slugs`` sequentially, one budgeted pass; return the summary (with per-store meta).

    ``sample_links``: links per store the run samples afterwards; the requests they need stay unspent
    here. The row's ``budget`` is the store's whole cap, which the samples count against too.
    ``listing_dir``: listings an earlier run saved (see ``stored_listing``).
    """
    if min_gap_s < MIN_GAP_S:
        raise ValueError(f"min_gap_s must be >= {MIN_GAP_S} (etiquette: 1 request/s per domain)")
    if requests_per_store < 1:
        raise ValueError("requests_per_store must be >= 1")
    rec = Recorder(http_get, None)  # raw pages are written by fetch_store, one file per store
    fx = rf.StoreFetcher(
        rec,
        throttle=rf.DomainThrottle(1.0 / min_gap_s) if min_gap_s > MIN_GAP_S else None,
        sleep=sleep,
    )
    t0 = time.monotonic()
    stores = []
    overrides = store_overrides or {}
    for gap, budget in overrides.values():
        if gap < MIN_GAP_S or budget < 1:
            raise ValueError(f"store override needs gap >= {MIN_GAP_S} and requests >= 1")
    for slug in slugs:
        rec.current_slug = slug
        budget = requests_per_store
        domain = STORE_REGISTRY[slug].domain or ""
        if slug in overrides:
            # The gap can be raised for this domain (never lowered). The budget is lowered, never
            # raised above the run's ``requests_per_store``, except for a RAISED_BUDGET_STORES
            # store, up to its ceiling.
            gap, cap = overrides[slug]
            fx._throttle.set_min_interval(domain, gap)  # noqa: SLF001
            ceiling = RAISED_BUDGET_STORES.get(slug)
            if ceiling is not None and cap > budget:
                budget = min(cap, ceiling)
            else:
                budget = min(budget, cap)
        # a redirecting store's other host may need its robots.txt read too, once by each of the two samples
        reserve = sample_links * 2 + 2 if slug in REDIRECTING_STORES else sample_links
        # An evidence-only run takes no other sample: the evidence may use the whole cap.
        reserve = reserve if sample_links and not listing_only else 0
        spend = max(budget - reserve, 1)
        row = fetch_store(
            fx,
            STORE_REGISTRY[slug],
            prev_meta.get(slug),
            spend,
            raw_dir,
            min(product_requests_per_store, spend),
            lastmod_ratio,
            saved_listing=stored_listing(listing_dir, slug, fx._now()),  # noqa: SLF001
            listing_only=listing_only,
        )
        row["http_429"] = rec.by_slug_status[slug].get("429", 0)
        row["budget"] = budget
        row["reserved"] = budget - spend
        stores.append(row)
    rates = request_rate_by_domain(rec.log)
    return {
        "mode": "delta_fetch",
        "requests_per_store": requests_per_store,
        "product_requests_per_store": product_requests_per_store,
        "min_gap_s": min_gap_s,
        "stores_attempted": len(stores),
        "outcomes": dict(Counter(s["status"] for s in stores)),
        "requests_total": len(rec.log),
        "http_status_counts": dict(rec.status_counts),
        "items_total": sum(s["items"] for s in stores),
        "est_requests_saved_by_reason": saved_by_reason(stores),
        # kept for compatibility: exactly the sum of est_requests_saved_by_reason (it mixes reasons)
        "est_requests_saved_total": sum(s.get("est_requests_saved", 0) for s in stores),
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        **rate_extremes(rates),
        "rate_by_domain": rates,
        "stores": stores,
    }


def parse_store_overrides(specs: list[str]) -> dict[str, tuple[float, int]]:
    """``["slug=3.0:40", ...]`` -> ``{slug: (min gap seconds, request budget)}``; ValueError if bad."""
    out: dict[str, tuple[float, int]] = {}
    for spec in specs:
        try:
            slug, rest = spec.split("=", 1)
            gap_s, req_s = rest.split(":", 1)
            gap, req = float(gap_s), int(req_s)
        except ValueError as exc:
            raise ValueError(f"{spec!r}: expected SLUG=GAP:REQUESTS") from exc
        if slug not in STORE_REGISTRY or gap < MIN_GAP_S or req < 1:
            raise ValueError(f"{spec!r}: unknown store, gap < {MIN_GAP_S} or requests < 1")
        out[slug] = (gap, req)
    return out


def saved_by_reason(stores: list[dict[str, Any]]) -> dict[str, int]:
    """Estimated requests saved per ``page_mode_reason`` (signed sums; a reason seen with no
    estimate, e.g. ``resuming``, appears with 0). Stores not in page mode contribute nothing."""
    out: dict[str, int] = {}
    for s in stores:
        reason = s.get("page_mode_reason")
        if reason:
            out[reason] = out.get(reason, 0) + int(s.get("est_requests_saved", 0))
    return out


def to_markdown(summary: dict[str, Any]) -> str:
    """Per-store table (counts and the stop detail, e.g. ``HTTP 422 on page 101: ...``)."""
    lines = [
        "| store | status | mode | pages | requests | items | new | changed | gone | baseline "
        "| sitemap_product_count | page_mode_reason | backlog | pages_needed | est_page_requests "
        "| est_requests_saved | 429 | seconds | detail |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summary["stores"]:
        detail = str(s.get("detail", "")).replace("|", "/")
        lines.append(
            f"| {s['slug']} | {s['status']} | {s['mode']} | {s['pages']} | {s['requests']} "
            f"| {s['items']} | {s.get('new', '')} | {s.get('changed', '')} | {s.get('gone', '')} "
            f"| {s.get('baseline', '')} | {s.get('sitemap_product_count', '')} "
            f"| {s.get('page_mode_reason', '')} | {s.get('backlog', '')} "
            f"| {s.get('pages_needed', '')} | {s.get('est_page_requests', '')} "
            f"| {s.get('est_requests_saved', '')} "
            f"| {s['http_429']} | {s['seconds']} | {detail} |"
        )
    by_reason = saved_by_reason(summary["stores"])
    split = ", ".join(f"{k}={v}" for k, v in sorted(by_reason.items())) or "none"
    lines += [
        "",
        f"Estimated requests saved by page mode, by reason (backlog - est. page requests): {split}",
    ]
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
        "--listing-dir",
        type=Path,
        default=None,
        help="*__sitemap.json.gz of an earlier run: used instead of reading the sitemap again when "
        "read on the same UTC day",
    )
    ap.add_argument(
        "--listing-only",
        action="store_true",
        help="read robots.txt and the sitemap, nothing else (evidence-only runs)",
    )
    ap.add_argument(
        "--state-out",
        type=Path,
        default=None,
        help="fetch-state.json.gz written right after the fetch (default: next to --out)",
    )
    ap.add_argument(
        "--requests-per-store",
        type=int,
        default=DEFAULT_REQUESTS_PER_STORE,
        help="one shared request budget per store per run (pages + collections + sitemap + products)",
    )
    ap.add_argument(
        "--min-gap", type=float, default=DEFAULT_MIN_GAP_S, help="seconds between requests"
    )
    ap.add_argument(
        "--lastmod-unusable-ratio",
        type=float,
        default=DEFAULT_LASTMOD_UNUSABLE_RATIO,
        help="share of handles whose sitemap lastmod moved above which a store is refreshed in pages",
    )
    ap.add_argument(
        "--product-requests-per-store",
        type=int,
        default=DEFAULT_PRODUCT_REQUESTS,
        help="cap on per-handle product requests per store per run (inside --requests-per-store)",
    )
    ap.add_argument(
        "--store-override",
        action="append",
        default=[],
        metavar="SLUG=GAP:REQUESTS",
        help="gentler pacing for one store, e.g. mohanlalsons=3.0:40 (gap seconds, request "
        "budget); adds to / replaces the DEFAULT_STORE_OVERRIDES entry of that store",
    )
    args = ap.parse_args(argv)
    if (
        args.min_gap < MIN_GAP_S
        or args.requests_per_store < 1
        or args.product_requests_per_store < 1
    ):
        print(
            f"--min-gap must be >= {MIN_GAP_S}; --requests-per-store must be >= 1", file=sys.stderr
        )
        return 2
    try:
        overrides = {**DEFAULT_STORE_OVERRIDES, **parse_store_overrides(args.store_override)}
    except ValueError as exc:
        print(f"bad --store-override: {exc}", file=sys.stderr)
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
        requests_per_store=args.requests_per_store,
        min_gap_s=args.min_gap,
        product_requests_per_store=args.product_requests_per_store,
        lastmod_ratio=args.lastmod_unusable_ratio,
        store_overrides=overrides,
        sample_links=SAMPLE_LINKS,
        listing_dir=args.listing_dir,
        listing_only=args.listing_only,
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
