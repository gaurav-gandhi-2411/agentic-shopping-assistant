"""Read a triggered store's product feed to its end, over several runs (docs/ops/first-gated-rollout.md, section 5.7).

A held row that left the sitemap may only have a new address. The feed says so: it lists the same product id under the
new handle. ``read_on`` continues where the last run stopped, inside the requests the store has left, and
remembers what the feed showed about the held rows the sitemap does not list. Pages are also saved with the run's other raw pages,
so that a build of the same run updates those products.
"""

from __future__ import annotations

import gzip
import json
import urllib.robotparser
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import refresh_feed as rf
from delta_fetch import PAGE_CAP_MARKER, SITEMAP_FIRST

from src.config.store_registry import STORE_REGISTRY
from src.refresh import drop_rule
from src.refresh import incremental as inc
from src.refresh.delta import canonical_handle

LAST_PAGE = 25_000 // rf.FEED_PAGE_SIZE  # a store's feed returns no more than 25,000 products
STATUS = "feed_page:"  # status prefix of a feed request in the evidence report


def seen_in(products: list[dict]) -> dict[str, tuple[str, bool | None]]:
    """Product id -> (canonical handle, in stock; None when the feed does not say)."""
    out: dict[str, tuple[str, bool | None]] = {}
    for p in products:
        if not isinstance(p, dict) or p.get("id") is None:
            continue
        it = inc.item_view(p)
        stock = bool(it["available"]) if it["availability_known"] else None
        out[str(p["id"])] = canonical_handle(str(p.get("handle") or "")), stock
    return out


def start(now: datetime) -> dict[str, Any]:
    """A feed nobody has read yet."""
    return {"next_page": 1, "started": now.isoformat(), "done": "", "seen": {}}


def note(
    feed: dict[str, Any], seen: dict[str, tuple[str, bool | None]], unlisted: set[str], now: datetime
) -> dict[str, Any]:
    """``feed`` with what was seen about the ``unlisted`` held rows."""
    new = {a: [h, stock, now.isoformat()] for a, (h, stock) in seen.items() if a in unlisted}
    kept = {a: v for a, v in feed["seen"].items() if a in unlisted}
    return {**feed, "seen": {**kept, **new}}


def read_on(
    slug: str,
    feed: dict[str, Any] | None,
    unlisted: set[str],
    raw_dir: Path,
    http_get: rf.HttpGet,
    throttle: rf.DomainThrottle,
    robots_txt: dict[str, str],
    left: int,
    now: Callable[[], datetime],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, tuple[str, bool | None]]]:
    """Continue reading with at most ``left`` requests: the feed's new position, one report row per request,
    and every product seen. A 429 or any answer that is no feed page stops the reading for this run."""
    begun = now()
    if not feed or begun - datetime.fromisoformat(feed["started"]) > drop_rule.VALIDITY:
        feed = start(begun)
    rows: list[dict[str, Any]] = []
    seen: dict[str, tuple[str, bool | None]] = {}
    record = STORE_REGISTRY[slug]
    domain = record.domain or ""
    rules = urllib.robotparser.RobotFileParser()
    if domain not in robots_txt:
        return feed, rows, seen  # its rules were not read in this run: ask nothing
    rules.parse(robots_txt[domain].splitlines())
    headers = {"User-Agent": rf.USER_AGENT, "Accept": "application/json"}
    while not feed["done"] and len(rows) < left:
        page = feed["next_page"]
        url = record.feed_url(page) or ""
        if not url or not rules.can_fetch(rf.ROBOTS_TOKEN, url):
            break
        throttle.wait(urlsplit(url).hostname or domain)
        try:
            resp = http_get(url, headers, 20.0)
        except rf.NetworkError:
            resp = None
        code = str(resp.status) if resp else "network_error"
        row = {"store": slug, "article_id": "", "url": url, "requests": 1, "final_url": url}
        # a 429 keeps its own name: the later samples look for it and leave the store alone
        rows.append({**row, "status": code if code == "429" else STATUS + code})
        if resp is None:
            break
        if resp.status == 400 and PAGE_CAP_MARKER in resp.body:
            feed = {**feed, "done": now().isoformat()}
            break
        if resp.status != 200:
            break
        try:
            batch = json.loads(resp.body)["products"]
            if not isinstance(batch, list):
                raise TypeError
        except (ValueError, KeyError, TypeError):
            break
        got = seen_in(batch)
        seen.update(got)
        feed = note({**feed, "next_page": page + 1}, got, unlisted, now())
        if batch:
            seq = len(list(raw_dir.glob(f"{slug}__p*.json.gz"))) + 1
            (raw_dir / f"{slug}__p{seq:04d}.json.gz").write_bytes(
                gzip.compress(json.dumps({"products": batch}).encode("utf-8"))
            )
        if len(batch) < rf.FEED_PAGE_SIZE or page >= LAST_PAGE:
            feed = {**feed, "done": now().isoformat()}
    return feed, rows, seen


def read_by_the_fetch(store: dict[str, Any]) -> bool:
    """True when this run's fetch read the store's whole feed itself, from the first page to the end."""
    meta = store.get("meta") or {}
    pages = int(store.get("pages") or 0)
    return meta.get("crawl") == "complete" and store.get("mode") == SITEMAP_FIRST and pages >= 1 and (
        meta.get("next_page") == pages + 1
    )
