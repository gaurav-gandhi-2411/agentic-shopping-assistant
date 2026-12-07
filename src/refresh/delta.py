"""Change detection from a Shopify product sitemap (pure functions; no network, no XML parser).

``sitemap.xml`` lists ``sitemap_products_N.xml`` files; each ``<url>`` carries the product page
``<loc>`` (``.../products/<handle>``) and its ``<lastmod>``. Comparing that map with the handles
the previous state knows gives: NEW handles, CHANGED handles (lastmod newer than the stored one)
and GONE handles (known, absent from the sitemap). Only new and changed products are fetched.

Sitemaps are parsed with regexes, not ``xml.etree``: the stdlib parser expands entities, and a
hostile or broken sitemap must not be able to exhaust runner memory. A document with a DOCTYPE or
ENTITY declaration is rejected outright.
"""

from __future__ import annotations

import html
import re
from datetime import datetime, timezone
from urllib.parse import urlsplit

_SITEMAP_RE = re.compile(r"<sitemap\b[^>]*>(.*?)</sitemap>", re.S | re.I)
_URL_RE = re.compile(r"<url\b[^>]*>(.*?)</url>", re.S | re.I)
_LOC_RE = re.compile(r"<loc>\s*(.*?)\s*</loc>", re.S | re.I)
_LASTMOD_RE = re.compile(r"<lastmod>\s*(.*?)\s*</lastmod>", re.S | re.I)
HANDLE_RE = re.compile(r"[A-Za-z0-9._%~-]+")  # a handle becomes a URL path segment: allow-list it
MAX_SITEMAPS = 60  # product sitemaps hold up to 5,000 URLs each: 300K products per store
CAP_SITEMAP_CHARS = 20_000_000


class SitemapError(ValueError):
    """The sitemap text is unusable (entity declarations, wrong shape)."""


def _check(text: str) -> None:
    head = text[:4000].lower()
    if "<!doctype" in head or "<!entity" in text.lower():
        raise SitemapError("sitemap carries a DOCTYPE/ENTITY declaration")
    if len(text) > CAP_SITEMAP_CHARS:
        raise SitemapError("sitemap too large")


def parse_sitemap_index(text: str, domain: str) -> list[str]:
    """Product sitemap URLs from ``sitemap.xml``: same host as ``domain``, https, ``products`` in
    the file name, at most ``MAX_SITEMAPS``. Foreign hosts are ignored (never followed)."""
    _check(text)
    out: list[str] = []
    for block in _SITEMAP_RE.findall(text):
        m = _LOC_RE.search(block)
        if not m:
            continue
        url = html.unescape(m.group(1))
        parts = urlsplit(url)
        if parts.scheme == "https" and parts.hostname == domain and "product" in parts.path:
            out.append(url)
    return out[:MAX_SITEMAPS]


def handle_of(loc: str) -> str | None:
    """The product handle of a ``.../products/<handle>`` URL, or None when it is not one / unsafe."""
    path = urlsplit(html.unescape(loc)).path
    if "/products/" not in path:
        return None
    handle = path.rsplit("/products/", 1)[1].strip("/")
    return handle if handle and HANDLE_RE.fullmatch(handle) else None


def parse_product_sitemap(text: str) -> dict[str, str]:
    """``handle -> lastmod`` ('' when absent) for every product URL in one sitemap file."""
    _check(text)
    out: dict[str, str] = {}
    for block in _URL_RE.findall(text):
        m = _LOC_RE.search(block)
        handle = handle_of(m.group(1)) if m else None
        if handle is None:
            continue
        lm = _LASTMOD_RE.search(block)
        out[handle] = html.unescape(lm.group(1)) if lm else ""
    return out


def _parse_ts(value: str) -> datetime | None:
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def is_newer(sitemap_lastmod: str, known_lastmod: str) -> bool:
    """True when the sitemap's lastmod is later than the stored one. Unparsable or missing on
    either side counts as changed (re-fetching one product is cheap; missing a change is not)."""
    new, old = _parse_ts(sitemap_lastmod), _parse_ts(known_lastmod)
    if new is None or old is None:
        return sitemap_lastmod != known_lastmod
    return new > old


def plan_delta(
    sitemap: dict[str, str], known: dict[str, list[str]]
) -> tuple[list[str], list[str], list[str]]:
    """``(new, changed, gone)`` handle lists, each sorted.

    ``known`` maps handle -> ``[product id, lastmod]`` as persisted in the state's store meta.
    """
    new = sorted(h for h in sitemap if h not in known)
    changed = sorted(h for h in sitemap if h in known and is_newer(sitemap[h], known[h][1]))
    gone = sorted(h for h in known if h not in sitemap)
    return new, changed, gone
