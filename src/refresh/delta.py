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
import unicodedata
from datetime import datetime, timezone
from urllib.parse import quote, unquote, urlsplit

_SITEMAP_RE = re.compile(r"<sitemap\b[^>]*>(.*?)</sitemap>", re.S | re.I)
_URL_RE = re.compile(r"<url\b[^>]*>(.*?)</url>", re.S | re.I)
_LOC_RE = re.compile(r"<loc>\s*(.*?)\s*</loc>", re.S | re.I)
_LASTMOD_RE = re.compile(r"<lastmod>\s*(.*?)\s*</lastmod>", re.S | re.I)
HANDLE_RE = re.compile(r"[A-Za-z0-9._%~-]+")  # a handle becomes a URL path segment: allow-list it
# Never decoded into, or accepted as, handle text: these change what a URL means or hide in a log.
_UNSAFE_IN_HANDLE = frozenset('/\\?#%"<>')
MAX_SITEMAPS = 60  # product sitemaps hold up to 5,000 URLs each: 300K products per store
CAP_SITEMAP_CHARS = 20_000_000


class SitemapError(ValueError):
    """The sitemap text is unusable (entity declarations, wrong shape)."""


# The closing root tag (or a self-closed, empty root) at the very end; trailing comments allowed.
_ROOT_END_RE = re.compile(
    r"(?:</(urlset|sitemapindex)\s*>|<(urlset|sitemapindex)\b[^<>]*/>)\s*(?:<!--(?:(?!-->).)*-->\s*)*\Z",
    re.S | re.I,
)


def require_whole(text: str, what: str, *roots: str) -> None:
    """Raise ``SitemapError`` unless ``text`` is a whole document with one of ``roots`` as its root.

    The regex parsing below reads whatever entries it finds, so an HTML page, an empty body or a
    file cut off half way answers 200 and simply lists fewer products. Where absence from the
    sitemap drops rows, that must read as "could not verify".
    """
    m = _ROOT_END_RE.search(text)
    if not m or (m.group(1) or m.group(2)).lower() not in roots:
        raise SitemapError(f"{what} is cut off or not a sitemap")


def _check(text: str) -> None:
    head = text[:4000].lower()
    if "<!doctype" in head or "<!entity" in text.lower():
        raise SitemapError("sitemap carries a DOCTYPE/ENTITY declaration")
    if len(text) > CAP_SITEMAP_CHARS:
        raise SitemapError("sitemap too large")


def same_site_hosts(domain: str) -> frozenset[str]:
    """The registered domain and its ``www.`` / apex alias (``libas.in`` <-> ``www.libas.in``).

    Run C: libas.in's sitemap.xml listed 48 children, all on ``www.libas.in``; the strict host
    comparison rejected every one. Nothing else is accepted.
    """
    bare = domain.removeprefix("www.")
    return frozenset({bare, f"www.{bare}"})


def index_children(text: str, domain: str) -> list[tuple[str, str]]:
    """Every child sitemap of ``sitemap.xml`` as ``(url, verdict)``: ``ok`` (followed), or why it is
    skipped: ``foreign_host`` (not ``domain`` or its www/apex alias), ``not_https``,
    ``not_product`` (no ``product`` in the path). The verdicts feed the diagnostics of a sitemap
    that yields no products."""
    _check(text)
    hosts = same_site_hosts(domain)
    out: list[tuple[str, str]] = []
    for block in _SITEMAP_RE.findall(text):
        m = _LOC_RE.search(block)
        if not m:
            continue
        url = html.unescape(m.group(1))
        parts = urlsplit(url)
        if parts.scheme != "https":
            verdict = "not_https"
        elif parts.hostname not in hosts:
            verdict = "foreign_host"
        elif "product" not in parts.path:
            verdict = "not_product"
        else:
            verdict = "ok"
        out.append((url, verdict))
    return out


def parse_sitemap_index(text: str, domain: str) -> list[str]:
    """Product sitemap URLs from ``sitemap.xml``: same host as ``domain``, https, ``products`` in
    the file name, at most ``MAX_SITEMAPS``. Foreign hosts are ignored (never followed)."""
    return [u for u, verdict in index_children(text, domain) if verdict == "ok"][:MAX_SITEMAPS]


def count_entries(text: str) -> dict[str, int]:
    """Counts for diagnostics: ``<sitemap>`` entries, ``<url>`` entries, and URLs with a product
    handle (``/products/<handle>``)."""
    urls = _URL_RE.findall(text)
    handles = 0
    for block in urls:
        m = _LOC_RE.search(block)
        handles += 1 if m and handle_of(m.group(1)) else 0
    return {"sitemap": len(_SITEMAP_RE.findall(text)), "url": len(urls), "product_url": handles}


def _is_plain_text(text: str) -> bool:
    """No URL-changing character, no space and no control character (format marks inside an emoji,
    category Cf, are allowed except the bidi overrides)."""
    return not any(
        c in _UNSAFE_IN_HANDLE
        or unicodedata.category(c) in ("Cc", "Cs", "Zs", "Zl", "Zp")
        or unicodedata.bidirectional(c) in ("LRE", "RLE", "LRO", "RLO", "PDF")
        for c in text
    )


def canonical_handle(handle: str) -> str:
    """The one spelling of a product handle used for every comparison: decoded text, NFC.

    A feed gives the text (``blissterry\u2122-joggers``), a sitemap its percent-encoding
    (``blissterry%E2%84%A2-joggers``). An escape that is not UTF-8, or that would decode to a
    character which changes the URL (``/``, ``?``, ``#``, ``%``, a space, a control character), is
    left exactly as written.
    """
    if "%" in handle:
        try:
            decoded = unquote(handle, errors="strict")
        except UnicodeDecodeError:
            return handle
        if not _is_plain_text(decoded):
            return handle
        handle = decoded
    return unicodedata.normalize("NFC", handle)


def handle_path(handle: str) -> str:
    """A canonical handle as a URL path segment. Letters, digits and ``-._~`` come back unchanged,
    anything else is percent-encoded; an escape ``canonical_handle`` left as written is not
    encoded twice."""
    return quote(handle, safe="%-._~")


def handle_of(loc: str) -> str | None:
    """The canonical product handle of a ``.../products/<handle>`` URL, or None when it is not one or
    is unsafe."""
    path = urlsplit(html.unescape(loc)).path
    if "/products/" not in path:
        return None
    handle = path.rsplit("/products/", 1)[1].strip("/")
    if not handle or not (HANDLE_RE.fullmatch(handle) or _is_plain_text(handle)):
        return None
    return canonical_handle(handle)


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
    sitemap: dict[str, str], known: dict[str, list[str]], crawled_at: str = ""
) -> tuple[list[str], list[str], list[str], list[str]]:
    """``(new, changed, gone, baseline)`` handle lists, each sorted.

    ``known`` maps handle -> ``[product id, updated_at, sitemap lastmod]`` (persisted in the state's
    store meta). ``lastmod`` is a baseline of the SITEMAP's own clock: product ``updated_at`` is a
    different clock (run C: nearly every product looked changed when the two were compared), so
    ``changed`` is "sitemap lastmod later than the stored sitemap lastmod". A known handle with no
    stored lastmod was fetched by the crawl: a lastmod later than ``crawled_at`` (when that crawl
    started, "" if unknown) is a change; any other is recorded now (``baseline``), NOT refetched.
    """
    new = sorted(h for h in sitemap if h not in known)
    changed, baseline = [], []
    for h in sorted(sitemap):
        if h not in known:
            continue
        stored = known[h][2] if len(known[h]) > 2 else ""
        if not stored:
            if sitemap[h] and crawled_at and is_newer(sitemap[h], crawled_at):
                changed.append(h)
            elif sitemap[h]:
                baseline.append(h)
        elif is_newer(sitemap[h], stored):
            changed.append(h)
    gone = sorted(h for h in known if h not in sitemap)
    return new, changed, gone, baseline
