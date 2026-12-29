"""Polite Shopify ``/products.json`` fetcher for the daily index refresh (Wave 1b V3(c)).

Etiquette (architect decision; the numbers live in ``src/config/store_registry.py``):

* at most ``FEED_MAX_REQUESTS_PER_SECOND`` (1) request per domain, robots.txt fetches included;
* User-Agent ``StyleMaitriRefresh/1.0 (+https://github.com/gaurav-gandhi-2411/agentic-shopping-assistant)``;
* robots.txt is fetched first and honoured (``Disallow`` and ``Crawl-delay``); an unreachable
  robots.txt (network error or 5xx) stops the store, a 404 means "no rules";
* HTTP 429 honours ``Retry-After`` ONCE per store, only when it is present and <= 60 s (sleep, then
  retry the same request through the limiter); a second 429, a longer or missing header stops the
  store for the run (``rate_limited``, with the item count fetched so far);
* 5xx: at most 2 retries with exponential backoff, then the store stops; no retry on other 4xx;
* pagination runs until an empty / short page, or a page that adds no new product id, with a hard
  safety cap of ``MAX_ITEMS`` products that marks the store ``capped`` (never silent);
* a challenge / bot-management page (Cloudflare marker, 403, persistent 503) stops the store. Unlike
  ``scripts/download_shopify.py`` there is NO curl TLS-fingerprint fallback here: evading a block is
  not polite. A stopped store is reported, never retried, and the orchestrator carries its rows over
  from the previous build;
* redirects are never followed by the HTTP client. ``StoreFetcher`` follows a 3xx only to https on
  the store's own domain or its ``www.`` alias, only when that host's robots.txt was read and allows
  the target, at most ``MAX_REDIRECTS`` hops; anything else stops the store (``redirect_refused``);
* stores with ``refresh_enabled=False`` (the per-store opt-out) are never contacted.

Pure stdlib. All network access goes through an injected ``http_get`` so tests use fixtures and make
no real request.
"""

from __future__ import annotations

import http.client
import json
import re
import string
import threading
import time
import urllib.error
import urllib.request
import urllib.robotparser
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.message import Message
from email.utils import parsedate_to_datetime
from typing import IO, NamedTuple
from urllib.parse import quote, urljoin, urlsplit

from src.config.store_registry import (
    FEED_MAX_REQUESTS_PER_SECOND,
    FEED_PAGE_SIZE,
    StoreRecord,
)

USER_AGENT = (
    "StyleMaitriRefresh/1.0 (+https://github.com/gaurav-gandhi-2411/agentic-shopping-assistant)"
)
ROBOTS_TOKEN = "StyleMaitriRefresh"  # product token matched against robots.txt groups
# Hard safety cap per store. The largest complete feed seen (voylla, 2026-11 rehearsal) has 12,172
# items; the three feeds the old 15,000 cap truncated are re-measured in
# reports/fetch/fetch_pass_2026-11-26.md. 100,000 is ~8x the largest complete feed, so a real
# store never reaches it while a runaway pager stays bounded (400 requests, ~7 min at 1 req/s).
MAX_ITEMS = 100_000
MAX_PAGES = MAX_ITEMS // FEED_PAGE_SIZE
REQUEST_TIMEOUT_S = 20.0
MAX_RETRY_AFTER_S = 60.0  # a longer ask than this stops the store instead of stalling the job
MAX_5XX_RETRIES = 2
BACKOFF_BASE_S = 2.0  # 5xx retry waits: 2 s, then 4 s
MAX_CRAWL_DELAY_S = 30.0  # a larger robots Crawl-delay than this is treated as "do not crawl"
MAX_BODY_CHARS = 50_000_000  # a hostile or broken feed cannot exhaust runner memory

# Markers seen on bot-management interstitials (same list as scripts/download_shopify.py).
CHALLENGE_MARKERS = (
    "verifying your connection",
    "checking your browser",
    "cf-browser-verification",
    "cloudflare",
    "attention required",
)

# Terminal per-store outcomes (machine-readable in the refresh summary).
OK = "ok"
OPTED_OUT = "opted_out"
ROBOTS_DISALLOWED = "robots_disallowed"
BUDGET_USED = "budget_used"  # the store's request cap left no room for a page or a redirect hop
BUDGET_USED_5XX = "budget_used_5xx"  # same, for the retry of a server error: the store was failing
ROBOTS_UNREACHABLE = "robots_unreachable"
CHALLENGE = "challenge"
RATE_LIMITED = "rate_limited"
HTTP_ERROR = "http_error"
CAPPED = "capped"
NOT_SHOPIFY = "not_shopify"
EMPTY = "empty"
NETWORK_ERROR = "network_error"
REDIRECT_REFUSED = "redirect_refused"

REDIRECT_STATUSES = (301, 302, 303, 307, 308)
MAX_REDIRECTS = 3  # hops one request may follow; the next one stops the store


class HttpResponse(NamedTuple):
    """Minimal response: lower-cased header names."""

    status: int
    headers: dict[str, str]
    body: str


HttpGet = Callable[[str, dict[str, str], float], HttpResponse]


class NetworkError(Exception):
    """The request could not be made (DNS, TLS, timeout). HTTP error statuses are NOT raised."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow a redirect: the 3xx comes back to the caller with its ``Location`` header.

    urllib would otherwise land on any host, whose robots.txt was never read and whose etiquette
    (rate, Crawl-delay) the fetcher cannot enforce. ``StoreFetcher`` decides whether to follow.
    """

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: Message,
        newurl: str,
    ) -> None:
        # None: urllib raises HTTPError for the 3xx, which urllib_get returns as a status
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def urllib_get(url: str, headers: dict[str, str], timeout: float) -> HttpResponse:
    """The real ``http_get``: stdlib urllib, https only, never raises on an HTTP status.

    Redirects are NOT followed: a 3xx is returned as is (see ``_NoRedirect``).
    """
    if not url.startswith("https://"):
        raise NetworkError("only https URLs are fetched")
    req = urllib.request.Request(url, headers=headers, method="GET")  # noqa: S310 - https checked
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            body = resp.read(MAX_BODY_CHARS).decode("utf-8", "replace")
            return HttpResponse(resp.status, {k.lower(): v for k, v in resp.headers.items()}, body)
    except urllib.error.HTTPError as exc:
        body = exc.read(MAX_BODY_CHARS).decode("utf-8", "replace")
        return HttpResponse(exc.code, {k.lower(): v for k, v in exc.headers.items()}, body)
    except (
        urllib.error.URLError,
        TimeoutError,
        OSError,
        ValueError,  # incl. UnicodeEncodeError: a URL http.client cannot encode
        http.client.HTTPException,  # incl. InvalidURL: one bad URL must stop one store, not the run
    ) as exc:
        raise NetworkError(type(exc).__name__) from exc


def site_key(host: str) -> str:
    """``www.x`` and ``x`` are one site (sitemaps often live on the alias): one key for both."""
    return host.removeprefix("www.")


def redirect_target(url: str, location: str | None, site: str) -> tuple[str, str]:
    """Resolve a redirect's ``Location`` against ``url``: ``(target, "")`` or ``("", why refused)``.

    Only https, default-port targets on the store's own site (``site`` = domain without ``www.``,
    so the bare host or its ``www.`` alias) qualify; whether the target's robots.txt allows it is
    the caller's check. Look-alikes (``wwwlibas.in``, ``libas.in.evil.com``, ``libas.in.``) differ
    from ``site`` after ``site_key`` and are refused, as in ``StoreFetcher.robots_allows``.
    """
    src = urlsplit(url).hostname or ""
    if not location or not location.strip():
        return "", f"{src} -> ?: redirect without a Location header"
    target = urljoin(url, location.strip())
    parts = urlsplit(target)
    host = parts.hostname or ""
    try:
        port = parts.port
    except ValueError:
        port = -1
    if parts.scheme != "https":
        return "", f"{src} -> {host or target[:60]}: target is not https"
    if (
        not host
        or site_key(host) != site
        or port not in (None, 443)
        or parts.username is not None  # user@host tricks: never send, never trust
    ):
        return "", f"{src} -> {host or target[:60]}: not the store's domain or its www alias"
    # Quote spaces / non-ASCII like urllib's own redirect handler did (already-quoted %XX and URL
    # punctuation stay): http.client refuses to send an unquoted one. The host was validated above.
    return quote(target, safe=string.punctuation), ""


class DomainThrottle:
    """Enforces a minimum interval between requests to the same domain (monotonic clock)."""

    def __init__(
        self,
        max_per_second: float = FEED_MAX_REQUESTS_PER_SECOND,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_per_second <= 0:
            raise ValueError("max_per_second must be positive")
        self.min_interval = 1.0 / max_per_second
        self._clock = clock
        self._sleep = sleep
        self._last: dict[str, float] = {}
        self._interval: dict[str, float] = {}
        self._lock = threading.Lock()  # one limiter may serve several threads

    def set_min_interval(self, domain: str, seconds: float) -> None:
        """Raise (never lower) the interval for ``domain`` (robots Crawl-delay)."""
        domain = site_key(domain)
        self._interval[domain] = max(self._interval.get(domain, 0.0), seconds)

    def wait(self, domain: str) -> None:
        """Block until the next request to ``domain`` is allowed, then record it.

        ``www.x`` and ``x`` share one budget: they are the same site (a sitemap may live on the
        alias), so the 1 request/s ceiling must hold across both.
        """
        domain = site_key(domain)
        with self._lock:
            interval = max(self.min_interval, self._interval.get(domain, 0.0))
            last = self._last.get(domain)
            if last is not None:
                remaining = interval - (self._clock() - last)
                if remaining > 0:
                    self._sleep(remaining)
            self._last[domain] = self._clock()


# Process-wide limiter: every StoreFetcher built without an explicit throttle shares it, so two
# fetchers in one process can never exceed FEED_MAX_REQUESTS_PER_SECOND against the same domain.
GLOBAL_THROTTLE = DomainThrottle()


def parse_retry_after(value: str | None, *, now: datetime | None = None) -> float | None:
    """``Retry-After`` as seconds: delta-seconds or an HTTP-date. None when absent or unparseable."""
    if not value:
        return None
    text = value.strip()
    if re.fullmatch(r"\d+", text):
        return float(text)
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - (now or datetime.now(timezone.utc))).total_seconds())


def has_challenge_marker(resp: HttpResponse) -> bool:
    """True when the body head carries a bot-management marker."""
    head = resp.body[:2000].lower()
    return any(m in head for m in CHALLENGE_MARKERS)


def looks_like_challenge(resp: HttpResponse) -> bool:
    """A bot-management page: 403/503, or any 200/other body carrying a challenge marker."""
    return resp.status in (403, 503) or has_challenge_marker(resp)


@dataclass
class FetchResult:
    """One store's outcome. ``products`` is non-empty only for ``status == "ok"``."""

    slug: str
    status: str
    pages: int = 0
    requests: int = 0
    detail: str = ""
    fetched_at: str = ""
    items_fetched: int = 0  # distinct products fetched so far; kept when ``products`` is dropped
    rate_limit_retries: int = 0  # 429 waits already spent on this store (policy: at most 1)
    # Hard cap on ``requests``: nothing is sent once it is reached, robots.txt, retries and
    # redirect hops included (``delta_fetch`` sets it). None: no cap.
    request_cap: int | None = None
    products: list[dict] = field(default_factory=list)

    def summary(self) -> dict[str, object]:
        """JSON-safe view without the product payload."""
        return {
            "slug": self.slug,
            "status": self.status,
            "pages": self.pages,
            "requests": self.requests,
            "products": len(self.products),
            "items_fetched": self.items_fetched,
            "detail": self.detail,
            "fetched_at": self.fetched_at,
        }


class StoreFetcher:
    """Fetch stores one at a time through one throttle. ``http_get`` is injectable for tests."""

    def __init__(
        self,
        http_get: HttpGet = urllib_get,
        *,
        throttle: DomainThrottle | None = None,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self._get = http_get
        self._throttle = throttle or GLOBAL_THROTTLE
        self._sleep = sleep
        self._now = now
        self._headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
        self.requests_by_domain: dict[str, int] = {}
        # robots.txt rules per domain, set by _check_robots; None = no robots file (no rules).
        # _page checks every URL against them, not just /products.json: the delta fetch also reads
        # sitemaps, /products/<handle>.js|.json and collection pages (final review of #172).
        self._robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}
        # Domains whose first HTTP 429 stops the store (no Retry-After wait): stores allowed a
        # budget above the run default (delta_fetch.RAISED_BUDGET_STORES) get no second chance.
        self.stop_on_first_429: set[str] = set()
        self._site = ""  # current store's domain without "www."; set by _check_robots
        self._refused: dict[str, str] = {}  # host -> why its robots.txt refused the crawl

    def robots_allows(self, url: str) -> tuple[bool, str]:
        """Whether ``url`` may be fetched under its domain's robots.txt, and why not.

        Fails closed: a domain whose robots.txt was never read is refused. robots.txt itself is
        always allowed (it is how the rules are read).
        """
        parts = urlsplit(url)
        if parts.path == "/robots.txt":
            return True, ""
        domain = parts.hostname or ""
        # The cache outlives a store (one fetcher serves them all), so a cached host is only
        # usable by the store whose site it belongs to.
        if not self._site:  # no store started yet: nothing was read
            return False, f"robots.txt was not read for {domain}"
        if site_key(domain) != self._site:
            return False, f"{domain} is not part of the current store's site"
        if domain in self._refused:
            return False, self._refused[domain]
        if domain not in self._robots:
            return False, f"robots.txt was not read for {domain}"
        parser = self._robots[domain]
        if parser is not None and not parser.can_fetch(ROBOTS_TOKEN, url):
            return False, f"robots.txt disallows {parts.path}"
        return True, ""

    def _known_refused(self, url: str) -> bool:
        """Whether a robots.txt ALREADY read (or refused) forbids ``url``; sends nothing."""
        host = urlsplit(url).hostname or ""
        seen = host in self._robots or host in self._refused
        return seen and not self.robots_allows(url)[0]

    def _fetch(self, url: str) -> HttpResponse:
        domain = urlsplit(url).hostname or ""
        self._throttle.wait(domain)
        self.requests_by_domain[domain] = self.requests_by_domain.get(domain, 0) + 1
        return self._get(url, self._headers, REQUEST_TIMEOUT_S)

    def _load_robots(self, domain: str, result: FetchResult) -> bool:
        """Read and store ``domain``'s robots.txt; False (with ``result`` set) when the store must stop.

        Every read and hop counts in ``result.requests`` and none is sent past its cap
        (``BUDGET_USED``; nothing is cached then, so the next run reads it again).
        A redirect of robots.txt to the same site (bare <-> www, same path, at most MAX_REDIRECTS
        hops) is followed and its answer is the rules of ``domain``. A redirect anywhere else is
        ``redirect_refused`` (not ``robots_unreachable``: the host answered, the redirect is what
        was refused, and that is the status an operator greps for); the store stops, fail closed.
        """
        url = f"https://{domain}/robots.txt"
        if self._capped(result, f"for robots.txt of {domain}"):
            return False
        try:
            result.requests += 1
            resp = self._fetch(url)
            hops = 0
            while resp.status in REDIRECT_STATUSES:
                target, why = redirect_target(url, resp.headers.get("location"), self._site)
                if target and urlsplit(target).path != "/robots.txt":
                    why = (
                        f"{domain} -> {urlsplit(target).hostname}: robots.txt moved to another path"
                    )
                elif target and hops >= MAX_REDIRECTS:
                    why = f"{domain} -> {urlsplit(target).hostname}: more than {MAX_REDIRECTS} redirects"
                if why:
                    result.status = REDIRECT_REFUSED
                    result.detail = f"robots.txt redirect refused: {why}"
                    return False
                hops += 1
                url = target
                if self._capped(result, f"to follow the robots.txt redirect of {domain}"):
                    return False
                result.requests += 1
                resp = self._fetch(url)
        except NetworkError as exc:
            result.status, result.detail = ROBOTS_UNREACHABLE, f"robots.txt: {exc}"
            return False
        if resp.status >= 500 or resp.status in (401, 403, 429):
            # Fail closed: not knowing the rules is not permission.
            result.status, result.detail = ROBOTS_UNREACHABLE, f"robots.txt HTTP {resp.status}"
            return False
        if resp.status >= 400:  # 404 etc.: no robots file means no rules
            self._robots[domain] = None
            return True
        parser = urllib.robotparser.RobotFileParser()
        parser.parse(resp.body.splitlines())
        delay = parser.crawl_delay(ROBOTS_TOKEN)
        if delay is not None and float(delay) > MAX_CRAWL_DELAY_S:
            # Never cache the parser of a refused host: a later request would skip the re-read and
            # pass without the delay. The refusal is cached instead and sticks for this fetcher.
            why = f"robots.txt Crawl-delay {delay}s exceeds {MAX_CRAWL_DELAY_S}s"
            self._refused[domain] = why
            result.status, result.detail = ROBOTS_DISALLOWED, why
            return False
        if delay is not None:
            self._throttle.set_min_interval(domain, float(delay))
        self._robots[domain] = parser
        return True

    def _check_robots(self, record: StoreRecord, result: FetchResult) -> bool:
        """True when ``/products.json`` may be fetched; otherwise sets ``result`` and returns False."""
        assert record.domain is not None
        domain = record.domain
        self._site = site_key(domain)
        if not self._load_robots(domain, result):
            return False
        parser = self._robots[domain]
        if parser is not None and not parser.can_fetch(
            ROBOTS_TOKEN, f"https://{domain}/products.json"
        ):
            result.status, result.detail = ROBOTS_DISALLOWED, "robots.txt disallows /products.json"
            return False
        return True

    def _ensure_robots(self, url: str, result: FetchResult) -> bool:
        """Read robots.txt for the store's other same-site host (bare <-> www) on first use.

        Sitemap indexes often list children on ``www.<domain>`` while the registry holds the bare
        domain (dry run #3: 9 stores refused). Only that alias qualifies; any other host stays
        unread, so ``robots_allows`` refuses it. The read counts like any other request. False
        means the store must stop (``result`` is set).
        """
        parts = urlsplit(url)
        host = parts.hostname or ""
        if parts.path == "/robots.txt" or host in self._robots or host in self._refused:
            return True
        if not self._site or site_key(host) != self._site:
            return True  # not this store's site: robots_allows refuses it, fail closed
        return self._load_robots(host, result)

    def fetch_store(self, record: StoreRecord) -> FetchResult:
        """Fetch every page of one store's feed, or stop at the first etiquette problem."""
        result = FetchResult(slug=record.slug, status=OK, fetched_at=self._now().isoformat())
        if not record.refresh_enabled or record.source_type != "shopify" or not record.domain:
            result.status, result.detail = OPTED_OUT, "refresh_enabled is False or no feed"
            return result
        if not self._check_robots(record, result):
            return result

        seen_ids: set[object] = set()
        for page in range(1, MAX_PAGES + 1):
            url = record.feed_url(page)
            assert url is not None
            resp = self._page(url, result)
            if resp is None:
                break  # result already holds the stop reason
            if resp.status == 404:
                result.status, result.detail = NOT_SHOPIFY, f"HTTP 404 on page {page}"
                break
            if looks_like_challenge(resp):
                result.status, result.detail = CHALLENGE, f"challenge page on page {page}"
                break
            if resp.status != 200:
                result.status, result.detail = HTTP_ERROR, f"HTTP {resp.status} on page {page}"
                break
            try:
                batch = json.loads(resp.body)["products"]
                if not isinstance(batch, list):
                    raise TypeError("products is not a list")
            except (ValueError, KeyError, TypeError):
                result.status, result.detail = NOT_SHOPIFY, f"not a products.json on page {page}"
                break
            if not batch:
                break
            fresh = []
            for p in batch:
                if not isinstance(p, dict):
                    continue
                pid = p.get("id")
                if pid is not None:
                    if pid in seen_ids:
                        continue
                    seen_ids.add(pid)
                fresh.append(p)
            if not fresh:  # page repeats known ids (store ignores ?page=N): exhausted
                break
            result.products.extend(fresh)
            result.items_fetched = len(result.products)
            result.pages = page
            if len(batch) < FEED_PAGE_SIZE:
                break
        else:  # MAX_PAGES full, all-new pages and still not exhausted: never silent
            result.status = CAPPED
            result.detail = (
                f"safety cap hit: {MAX_PAGES} pages / {result.items_fetched} items "
                f"(MAX_ITEMS={MAX_ITEMS}); feed not exhausted"
            )
        if result.status == OK and not result.products:
            result.status, result.detail = EMPTY, "feed returned no products"
        if result.status != OK:
            result.products = []  # a partial store is never used: carry over instead
        return result

    def _redirect_target(
        self, url: str, resp: HttpResponse, hops: int, result: FetchResult
    ) -> str | None:
        """The URL a 3xx may be followed to, or None with ``result`` set to ``redirect_refused``.

        Refused: no Location, not https, a host other than the store's domain or its www alias,
        more than MAX_REDIRECTS hops, or a target whose robots.txt cannot be read or disallows it.
        Nothing is sent to a refused target, and its robots.txt is read only for the www alias.
        """
        target, why = redirect_target(url, resp.headers.get("location"), self._site)
        if target and hops >= MAX_REDIRECTS:
            why = f"{urlsplit(url).hostname} -> {urlsplit(target).hostname}: more than {MAX_REDIRECTS} redirects"
        elif target:
            src, dst = urlsplit(url).hostname, urlsplit(target).hostname
            if not self._ensure_robots(target, result):  # sets robots_* status: re-label it
                if result.status == BUDGET_USED:  # our cap, not a refusal by the store
                    return None
                why = f"{src} -> {dst}: {result.detail}"
            else:
                allowed, reason = self.robots_allows(target)
                if not allowed:
                    why = f"{src} -> {dst}: {reason}"
        if why:
            result.status, result.detail = REDIRECT_REFUSED, f"redirect refused: {why}"
            return None
        return target

    @staticmethod
    def _capped(result: FetchResult, before: str, status: str = BUDGET_USED) -> bool:
        """True (and ``result`` set) when the store's request cap is reached."""
        if result.request_cap is None or result.requests < result.request_cap:
            return False
        result.status, result.detail = status, f"no request left {before}"
        return True

    def _page(self, url: str, result: FetchResult) -> HttpResponse | None:
        """One page with the 429 / 5xx policy; None (and ``result`` set) when the store must stop.

        Every request, retry and redirect hop counts in ``result.requests`` and none is sent past
        ``result.request_cap``; a retry that could not be sent is not waited for either."""
        if not self._ensure_robots(url, result):
            return None
        allowed, why = self.robots_allows(url)
        if not allowed:  # checked before the request is counted or sent
            result.status, result.detail = ROBOTS_DISALLOWED, why
            return None
        server_retries = 0
        hops = 0
        # By site, not exact host: libas's sitemap children are on www.libas.in.
        stop_sites = {site_key(d) for d in self.stop_on_first_429}
        max_429_waits = 0 if site_key(urlsplit(url).hostname or "") in stop_sites else 1
        if self._capped(result, "for another page"):
            return None
        while True:
            result.requests += 1
            try:
                resp = self._fetch(url)
            except NetworkError as exc:
                result.status, result.detail = NETWORK_ERROR, str(exc)
                return None
            if resp.status in REDIRECT_STATUSES:
                # urllib_get does not follow: every hop is checked, then sent as a new counted
                # request through the same throttle and 429 / 5xx policy.
                # A redirect that would be refused anyway is reported as refused, cap or no cap.
                # An alias whose robots.txt was never read is a cap stop too: reading it now is
                # one more request.
                followable = redirect_target(url, resp.headers.get("location"), self._site)[0]
                if (
                    followable
                    and hops < MAX_REDIRECTS
                    and not self._known_refused(followable)
                    and self._capped(result, "to follow a redirect")
                ):
                    return None
                target = self._redirect_target(url, resp, hops, result)
                if target is None:
                    return None
                hops += 1
                url = target
                if self._capped(result, "to follow a redirect"):  # its robots.txt took the last
                    return None
                continue
            if resp.status == 429:
                header = resp.headers.get("retry-after")
                wait = parse_retry_after(header, now=self._now())
                if (
                    result.rate_limit_retries >= max_429_waits
                    or wait is None
                    or wait > MAX_RETRY_AFTER_S
                    or (result.request_cap is not None and result.requests >= result.request_cap)
                ):
                    result.status = RATE_LIMITED
                    result.detail = (
                        f"HTTP 429, Retry-After={header!r}, after {result.rate_limit_retries} "
                        f"retry; {result.items_fetched} items fetched before stopping"
                    )
                    return None
                result.rate_limit_retries += 1
                self._sleep(wait)  # the retry still goes through the per-domain limiter
                continue
            if resp.status >= 500 and not has_challenge_marker(resp):
                if server_retries < MAX_5XX_RETRIES:
                    if self._capped(result, f"to retry after HTTP {resp.status}", BUDGET_USED_5XX):
                        return None
                    self._sleep(BACKOFF_BASE_S * 2**server_retries)
                    server_retries += 1
                    continue
                if resp.status != 503:  # a persistent 503 stays "challenge" in the caller
                    result.status = HTTP_ERROR
                    result.detail = f"HTTP {resp.status} after {MAX_5XX_RETRIES} retries"
                    return None
            return resp
