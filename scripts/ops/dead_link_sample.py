"""Dead-link sample of the SERVED catalogue (R3 6e dry run).

Two steps, so the runner needs no catalogue file:

    # offline, once (writes the committed sample; seed 42, <= 40 URLs, one per store first)
    python scripts/ops/dead_link_sample.py make --catalogue <catalogue.parquet> --out sample.json

    # on the GitHub runner (the only place that touches the stores)
    python scripts/ops/dead_link_sample.py check --sample sample.json --out dead_links.json

    # rollout dry run: sample the WOULD-BE index (the built index-state.npz, carried-over rows
    # included), not the served catalogue; --prev-state marks rows carried over unchanged
    python scripts/ops/dead_link_sample.py make-from-state --state out/index-state.npz \
        [--prev-state prev/index-state.npz] [--carried-only] --out sample.json
    # --carried-only: only rows with no verified in-stock refetch this run (seed content hash)

``check`` GETs each sampled product page (the stdlib client has no HEAD), https only, with the same
identified User-Agent, robots.txt check and <= 1 request/s per domain as the feed fetcher. A 429 stops
that domain for the run (no retry, no probing). Output: status counts per store. The client does not
follow redirects; ``check`` follows one only to the store's own site (bare host or www alias, https)
once that host's robots.txt is read and allows the target, at most ``rf.MAX_REDIRECTS`` hops, and
shows the final status, so a product that redirects to a live page counts as 200. Any other redirect
is ``redirect_refused`` (not dead); 404/410 are dead, and so is a final 200 reached through an allowed
redirect onto a non-product page (``redirect_to_non_product:<kind>``, see ``product_path_kind``); a
network error is unverifiable.

    # launch gate (docs/ops/first-gated-rollout.md section 3), on the runner only:
    python scripts/ops/dead_link_sample.py gate --state <rolled-out index-state.npz> --seed 42 \
        --out-json dead_link_gate.json --out-md dead_link_gate.md
    # n=200 stratified (~5 per store); exit 0 PASS, 1 FAIL, 2 INCONCLUSIVE after one resample
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import urllib.robotparser
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import refresh_feed as rf  # noqa: E402

from src.config.store_registry import (  # noqa: E402
    STORE_REGISTRY,
    public_stores,
    refreshable_stores,
)

MAX_URLS = 40
SEED = 42  # project-wide determinism rule


REDIRECT_NON_PRODUCT = "redirect_to_non_product"  # dead reason prefix (rollout doc section 3)
_LOCALE_RE = re.compile(r"[A-Za-z]{2}(-[A-Za-z]{2})?")  # `/xx` or `/xx-yy`, first segment only


def product_path_kind(path: str) -> str:
    """Classify a URL path: ``product`` | ``homepage`` | ``collection`` | ``search`` | ``other``.

    Spec (docs/ops/first-gated-rollout.md section 3): after an optional locale prefix the path is a
    product page when it is ``/products/<handle>`` or ``/collections/<collection>/products/<handle>``
    with a non-empty handle. Implementation choices: query string and fragment are cut first, then the
    path is percent-decoded once; one trailing slash is ignored; ``products``/``collections``/
    ``search`` match case-insensitively as WHOLE segments; the locale prefix is exactly two letters
    or two letters, ``-``, two letters (any case), and only as the first segment; any empty segment
    inside the path (``//``) or a handle with extra segments after it is ``other``.
    """
    p = unquote(path.split("#", 1)[0].split("?", 1)[0])
    p = p.removesuffix("/")
    segs = p.split("/")[1:] if p.startswith("/") else p.split("/")
    if segs and _LOCALE_RE.fullmatch(segs[0]):
        segs = segs[1:]
    if segs == [""] or not segs:
        return "homepage"
    if "" in segs:
        return "other"
    head = segs[0].lower()
    if head == "products" and len(segs) == 2:
        return "product"
    if head == "collections":
        if len(segs) == 4 and segs[2].lower() == "products":
            return "product"
        return "collection"
    if head == "search":
        return "search"
    return "other"


def make_sample(catalogue: Path, n: int = MAX_URLS) -> list[dict[str, str]]:
    """Seeded sample: one served product per refreshable store first, then random fill up to ``n``."""
    import pandas as pd  # noqa: PLC0415

    df = pd.read_parquet(catalogue, columns=["article_id", "pdp_handle", "store"])
    df["store"] = df["store"].fillna("").astype(str).str.lower()
    df = df[df["store"].isin(public_stores() & refreshable_stores()) & df["pdp_handle"].notna()]
    return _stratified(df.drop_duplicates("article_id"), n)


def _stratified(df: Any, n: int) -> list[dict[str, str]]:
    """Seeded sample of a frame (article_id, pdp_handle, store[, carried_over]): one row per store
    first (stores in name order), then random fill up to ``n``. Deterministic for a given frame."""
    if df.empty:
        return []
    first = df.groupby("store", group_keys=False).sample(n=1, random_state=SEED)
    first = first.sort_values("store").head(n)
    rest = df.drop(first.index)
    fill = rest.sample(n=min(max(n - len(first), 0), len(rest)), random_state=SEED)
    return [_item(r) for r in [*first.itertuples(index=False), *fill.itertuples(index=False)]]


def _item(r: Any) -> dict[str, str]:
    """One sample entry from a frame row (store, article_id, pdp_handle[, carried_over])."""
    dom = STORE_REGISTRY[r.store].domain
    item = {"store": r.store, "article_id": str(r.article_id),
            "url": f"https://{dom}/products/{r.pdp_handle}"}
    if hasattr(r, "carried_over"):
        item["carried_over"] = bool(r.carried_over)  # type: ignore[assignment]
    return item


def make_sample_from_state(
    state: Path, prev_state: Path | None = None, n: int = MAX_URLS, carried_only: bool = False
) -> list[dict[str, str]]:
    """Seeded sample of the would-be rollout index; see ``_state_frame`` for the candidates."""
    return _stratified(_state_frame(state, prev_state, carried_only), n)


def _state_frame(state: Path, prev_state: Path | None, carried_only: bool) -> Any:
    """Seeded sample of the would-be rollout index (a built ``index-state.npz``).

    Every row of the state is a candidate, whether newly fetched or carried over. With
    ``prev_state``, a row whose (store, article_id, content_hash) is also in the previous state is
    flagged ``carried_over``: it was not fetched or changed this run, so nothing this run has
    verified it. Only public refreshable stores are sampled; rows without a handle are skipped.

    ``carried_only`` samples ONLY rows with no verified in-stock refetch this run: those still
    carrying the seed sentinel ``SEED_CONTENT_HASH``. A row that was fetched, priced and in stock
    (new, changed or unchanged) always gets a real Shopify content hash, so the sentinel is gone.
    Not exactly "never fetched": the builder also RETAINS rows whose fetched product had no
    availability signal (``availability_known=False``), unchanged from the seed, so they keep the
    sentinel although the store answered for them; that errs on the side of sampling more, which is
    conservative for dead-link risk. ``embedder == "seed"`` is not used because a changed row whose
    search_text is identical reuses the seed vectors (keeping that marker) although it was
    refetched; ``prev_state`` equality would also count unchanged rows this run DID fetch. Rows kept
    by the builder's ``retained`` and whole-store ``carried_over`` paths are the same ``StateRow``
    objects as the seed, so both carry the sentinel. With no such row (a branch run has no seed) the
    sample is empty, not an error.
    """
    import pandas as pd  # noqa: PLC0415

    from src.refresh import state as st  # noqa: PLC0415

    rows = st.read_rows_light(state)
    prev_keys = {(a, b, c) for a, b, c, _ in st.read_rows_light(prev_state)} if prev_state else set()
    if carried_only:
        rows = [r for r in rows if r[2] == st.SEED_CONTENT_HASH]
    recs = [
        {
            "article_id": aid,
            "pdp_handle": row.get("pdp_handle"),
            "store": store.lower(),
            "carried_over": carried_only or (store, aid, h) in prev_keys,
        }
        for store, aid, h, row in rows
    ]
    df = pd.DataFrame(recs, columns=["article_id", "pdp_handle", "store", "carried_over"])
    ok = public_stores() & refreshable_stores()
    df = df[df["store"].isin(ok) & df["pdp_handle"].notna() & (df["pdp_handle"] != "")]
    return df.drop_duplicates("article_id")


def slow_store_gaps() -> dict[str, float]:
    """Domain -> gap for the stores the fetch paces slower (``rf.SLOW_STORES``, 3.0 s)."""
    doms = [STORE_REGISTRY[s].domain for s in rf.SLOW_STORES if s in STORE_REGISTRY]
    return {d: rf.SLOW_STORE_GAP_S for d in doms if d}


def check(
    sample: list[dict[str, str]],
    http_get: rf.HttpGet = rf.urllib_get,
    throttle: rf.DomainThrottle | None = None,
    min_gaps: dict[str, float] | None = None,
    limit: int = MAX_URLS,
    carry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """GET every sampled URL politely; return per-store status counts and the dead ones.

    ``min_gaps`` maps a domain to a per-request gap in seconds (the slow-store pacing); it can only
    raise the throttle's 1 s floor. A robots.txt Crawl-delay for the project's token raises it too,
    and one above ``rf.MAX_CRAWL_DELAY_S`` counts as a disallow, as in ``StoreFetcher``.

    ``carry`` is the politeness memory (robots rules, stopped, unreadable and refused domains). Pass
    the same dict to a second call (the gate's resample) and a domain that answered 429 stays
    stopped, with no robots.txt re-read and no new request.
    """
    th = throttle or rf.DomainThrottle()
    for dom, gap in (min_gaps or {}).items():
        th.set_min_interval(dom, gap)
    headers = {"User-Agent": rf.USER_AGENT, "Accept": "text/html"}
    mem: dict[str, Any] = carry if carry is not None else {}
    robots: dict[str, urllib.robotparser.RobotFileParser | None] = mem.setdefault("robots", {})
    stopped: set[str] = mem.setdefault("stopped", set())
    # robots.txt answered 401/403/5xx or the network failed
    unreadable: set[str] = mem.setdefault("unreadable", set())
    # robots.txt Crawl-delay above the cap: "do not crawl"
    refused: set[str] = mem.setdefault("refused", set())
    rows: list[dict[str, Any]] = []

    def stop_site(*hosts: str) -> None:
        """Stop the whole site: the bare host and its www alias share one budget and one 429."""
        for h in hosts:
            stopped.update((h, rf.site_key(h), f"www.{rf.site_key(h)}"))

    def get(url: str, domain: str) -> rf.HttpResponse | None:
        th.wait(domain)
        try:
            return http_get(url, headers, 20.0)
        except rf.NetworkError:
            return None

    def read_robots(domain: str, site: str) -> None:
        """Read ``domain``'s robots.txt once. A redirect of it is followed only within ``site``."""
        if domain in robots:
            return
        url = f"https://{domain}/robots.txt"
        r = get(url, domain)
        for _ in range(rf.MAX_REDIRECTS):
            if r is None or r.status not in rf.REDIRECT_STATUSES:
                break
            url, _why = rf.redirect_target(url, r.headers.get("location"), site)
            if not url or urlsplit(url).path != "/robots.txt":
                r, url = None, ""  # foreign or odd redirect: unknown rules, fail closed
                break
            r = get(url, urlsplit(url).hostname or domain)
        if r is not None and r.status in rf.REDIRECT_STATUSES:
            r = None  # still redirecting after MAX_REDIRECTS hops: fail closed
        if r is not None and r.status == 429:
            stop_site(domain)
            robots[domain] = None
        elif r is not None and r.status == 200:
            p = urllib.robotparser.RobotFileParser()
            p.parse(r.body.splitlines())
            delay = p.crawl_delay(rf.ROBOTS_TOKEN)
            if delay is not None and float(delay) > rf.MAX_CRAWL_DELAY_S:
                refused.add(domain)  # same rule as StoreFetcher: too slow to crawl at all
                robots[domain] = None
            else:
                if delay is not None:
                    th.set_min_interval(domain, float(delay))
                robots[domain] = p
        elif r is None or r.status >= 500 or r.status in (401, 403):
            # fail closed like the main fetcher: unknown rules are not permission
            unreadable.add(domain)
            robots[domain] = None
        else:
            robots[domain] = None  # 404 etc.: no robots.txt, nothing disallowed

    def fetch_status(url: str, domain: str) -> tuple[str, str]:
        """GET ``url``; return ``(status, final_url)``, ``final_url`` empty when no redirect was
        followed. ``urllib_get`` no longer follows redirects, so each hop is checked here: it
        must stay on the store's site (bare host or www alias), https, and its host's robots.txt
        must be read and allow it; otherwise ``redirect_refused`` (not counted as dead).

        A final 200 reached through at least one allowed redirect whose path is not a product page
        is ``redirect_to_non_product:<kind>`` (dead; see ``product_path_kind``)."""
        site = rf.site_key(domain)
        followed = False
        for hop in range(rf.MAX_REDIRECTS + 1):
            host = urlsplit(url).hostname or domain
            resp = get(url, host)
            final = url if followed else ""
            if resp is None:
                return "network_error", final
            if resp.status == 429:
                stop_site(domain, host)  # stop this site politely, never re-probe
                return "429", final
            if resp.status not in rf.REDIRECT_STATUSES:
                if followed and resp.status == 200:
                    kind = product_path_kind(urlsplit(url).path)
                    if kind != "product":
                        return f"{REDIRECT_NON_PRODUCT}:{kind}", final
                return str(resp.status), final
            if hop >= rf.MAX_REDIRECTS:
                return "redirect_refused", final  # one hop too many: refuse before any robots request
            url, _why = rf.redirect_target(url, resp.headers.get("location"), site)
            if not url:
                return "redirect_refused", final
            followed = True
            host = urlsplit(url).hostname or domain
            read_robots(host, site)
            parser = robots[host]
            if (
                host in stopped
                or host in unreadable
                or host in refused
                or (parser is not None and not parser.can_fetch(rf.ROBOTS_TOKEN, url))
            ):
                return "redirect_refused", url
        return "redirect_refused", ""  # more than MAX_REDIRECTS hops

    for item in sample[:limit]:
        domain = item["url"].split("/")[2]
        status: str
        final_url = ""
        if domain in stopped:
            status = "skipped_after_429"
        else:
            read_robots(domain, rf.site_key(domain))
            parser = robots[domain]
            if domain in stopped:
                status = "skipped_after_429"
            elif domain in unreadable:
                status = "robots_unreadable"
            elif domain in refused:
                status = "robots_disallow"
            elif parser is not None and not parser.can_fetch(rf.ROBOTS_TOKEN, item["url"]):
                status = "robots_disallow"
            else:
                status, final_url = fetch_status(item["url"], domain)
        rows.append({**item, "status": status, **({"final_url": final_url} if final_url else {})})
    per_store: dict[str, dict[str, int]] = {}
    for row in rows:
        per_store.setdefault(row["store"], Counter())[row["status"]] += 1  # type: ignore[arg-type]
    carried = [r for r in rows if r.get("carried_over")]
    return {
        "n": len(rows),
        "carried_over_sampled": len(carried),
        "status_counts_carried_over": dict(Counter(r["status"] for r in carried)),
        "status_counts": dict(Counter(r["status"] for r in rows)),
        "per_store": {k: dict(v) for k, v in sorted(per_store.items())},
        "dead": [r for r in rows if is_dead(r["status"])],
        "rows": rows,
    }


# --- launch gate (docs/ops/first-gated-rollout.md section 3): n=200, stratified, with a verdict ---

GATE_N = 200
Z95 = 1.959963984540054  # two-sided 95 % normal quantile
MAX_POINT_RATE = 0.02  # standard-rate point estimate must be strictly below
MAX_UPPER_RATE = 0.05  # and so must its Wilson 95 % upper bound
MAX_UNVERIFIABLE_SHARE = 0.10  # more than this share of the sample is INCONCLUSIVE
# Statuses that are neither alive nor dead: the page could not be judged. "429" is the request
# that drew the rate limit; "skipped_after_429" are the rest of that domain.
UNVERIFIABLE = frozenset(
    {
        "redirect_refused",
        "robots_disallow",
        "robots_unreadable",
        "network_error",
        "skipped_after_429",
        "429",
    }
)
DEAD = frozenset({"404", "410"})


def is_dead(status: str) -> bool:
    """Dead: HTTP 404/410, or a same-site redirect to a non-product page (``check`` sets that status)."""
    return status in DEAD or status.startswith(f"{REDIRECT_NON_PRODUCT}:")


PASS, FAIL, INCONCLUSIVE = "PASS", "FAIL", "INCONCLUSIVE"
EXIT_CODES = {PASS: 0, FAIL: 1, INCONCLUSIVE: 2}
NON_STANDARD_LABEL = f"NON-STANDARD n \u2014 not the launch gate (pre-registered n is {GATE_N})"
EXIT_ERROR = 3  # the gate itself broke (bad state, bug): neither a pass nor a verdict


def allocate(capacity: dict[str, int], n: int) -> dict[str, int]:
    """Spread ``n`` over stores as evenly as their row counts allow (the strata).

    Water-filling in store-name order: an equal share each, the remainder one extra to the first
    stores, a store short of rows gives its unused share back to the others. Independent of the
    seed, so a resample draws the same strata.
    """
    alloc = dict.fromkeys(capacity, 0)
    left = min(n, sum(capacity.values()))
    active = sorted(s for s, c in capacity.items() if c > 0)
    while left > 0 and active:
        base, extra = divmod(left, len(active))
        given = 0
        for i, s in enumerate(active):
            take = min(base + (1 if i < extra else 0), capacity[s] - alloc[s])
            alloc[s] += take
            given += take
        left -= given
        active = [s for s in active if alloc[s] < capacity[s]]
    return alloc


def make_gate_sample(
    state: Path, n: int = GATE_N, seed: int = SEED, prev_state: Path | None = None
) -> list[dict[str, str]]:
    """Stratified sample for the launch gate: about ``n / stores`` links per store.

    Candidates are every public refreshable row of the built ``index-state.npz``. The per-store
    counts come from ``allocate`` (seed-independent); ``seed`` only picks which rows. The result is
    interleaved across stores so consecutive requests rarely hit the same domain.
    """
    df = _state_frame(state, prev_state, carried_only=False).sort_values(["store", "article_id"])
    by_store: dict[str, list[Any]] = {}
    for r in df.itertuples(index=False):
        by_store.setdefault(r.store, []).append(r)
    alloc = allocate({s: len(v) for s, v in by_store.items()}, n)
    picked: dict[str, list[dict[str, str]]] = {}
    for store in sorted(by_store):
        rng = random.Random(f"{seed}:{store}")  # noqa: S311 - sampling, not security
        picked[store] = [_item(r) for r in rng.sample(by_store[store], alloc[store])]
    out: list[dict[str, str]] = []
    for i in range(max(alloc.values(), default=0)):
        out += [picked[s][i] for s in sorted(picked) if i < len(picked[s])]
    return out


def wilson_upper(k: int, n: int, z: float = Z95) -> float:
    """Upper bound of the Wilson score interval for ``k`` of ``n`` (1.0 when ``n`` is 0)."""
    if n <= 0:
        return 1.0
    p = k / n
    z2 = z * z
    centre = p + z2 / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return min(1.0, (centre + half) / (1 + z2 / n))


def meets_bar(dead: int, scored: int, upper: float) -> bool:
    """Pass bar: point estimate strictly below 2 % AND Wilson upper strictly below 5 %.

    The point test is integer arithmetic (``dead / scored < 0.02`` as ``dead * 50 < scored``) so
    exactly 2 % fails without float noise.
    """
    return dead * 50 < scored and upper < MAX_UPPER_RATE


def verdict(dead: int, unverifiable: int, n: int) -> str:
    """PASS / FAIL / INCONCLUSIVE for ``n`` sampled links (unverifiable ones leave the base)."""
    if n <= 0 or unverifiable * 10 > n:  # more than 10 % cannot be judged: draw again
        return INCONCLUSIVE
    scored = n - unverifiable
    return PASS if meets_bar(dead, scored, wilson_upper(dead, scored)) else FAIL


def evaluate(report: dict[str, Any], seed: int) -> dict[str, Any]:
    """Turn a ``check`` report into the gate's numbers, lists and verdict."""
    rows = report["rows"]
    n = len(rows)
    dead = [{**r, "reason": r["status"]} for r in rows if is_dead(r["status"])]
    # Anything not 200 and not dead (403, 5xx, 451, a stray 3xx...) could not be interpreted: it
    # is unverifiable, never scored as a live link.
    unv = [
        {**r, "reason": r["status"] if r["status"] in UNVERIFIABLE else f"other_status:{r['status']}"}
        for r in rows
        if not is_dead(r["status"]) and r["status"] != "200"
    ]
    scored = n - len(unv)
    strata = Counter(r["store"] for r in rows)
    return {
        "seed": seed,
        "n": n,
        "strata": dict(sorted(strata.items())),
        "per_store": report["per_store"],
        "dead": dead,
        "unverifiable": unv,
        "scored": scored,
        "standard_rate": len(dead) / scored if scored else None,
        "strict_rate": (len(dead) + len(unv)) / n if n else None,
        "wilson_upper_standard": wilson_upper(len(dead), scored),
        "wilson_upper_strict": wilson_upper(len(dead) + len(unv), n),
        "verdict": verdict(len(dead), len(unv), n),
    }


def run_gate(
    state: Path,
    seed: int = SEED,
    n: int = GATE_N,
    resample_seed: int | None = None,
    *,
    prev_state: Path | None = None,
    http_get: rf.HttpGet = rf.urllib_get,
    throttle: rf.DomainThrottle | None = None,
    min_gaps: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run the launch gate; on INCONCLUSIVE draw once more (new seed, same strata).

    Both attempts are kept. The final verdict is the last attempt's, so a second INCONCLUSIVE
    stays INCONCLUSIVE (exit 2) rather than passing.
    """
    second = seed + 1 if resample_seed is None else resample_seed
    if second == seed:
        raise ValueError("the resample seed must differ from the first seed")
    th = throttle or rf.DomainThrottle()
    attempts: list[dict[str, Any]] = []
    carry: dict[str, Any] = {}  # a domain stopped on a 429 in attempt 1 stays stopped in attempt 2
    for s in (seed, second):
        sample = make_gate_sample(state, n, s, prev_state)
        report = check(sample, http_get, th, min_gaps, limit=len(sample), carry=carry)
        attempts.append(evaluate(report, s))
        if attempts[-1]["verdict"] != INCONCLUSIVE:
            break
    return {
        "n_requested": n,
        "seeds": [a["seed"] for a in attempts],
        "resampled": len(attempts) > 1,
        "same_strata": all(a["strata"] == attempts[0]["strata"] for a in attempts),
        "attempts": attempts,
        "verdict": attempts[-1]["verdict"],
    }


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.2f}%"


def gate_markdown(result: dict[str, Any], build_id: str = "", rollout_check: str = "") -> str:
    """Summary for the step summary: verdict, rates, per-store table, dead and unverifiable lists."""
    out = []
    if result.get("non_standard_n"):
        out += [f"# {NON_STANDARD_LABEL}", ""]
    out += [f"## Launch gate: dead links (n={result['n_requested']}): **{result['verdict']}**", ""]
    if build_id:
        out += [f"Rolled-out build: `{build_id}`", ""]
    if rollout_check:
        out += [f"Rollout check: {rollout_check}", ""]
    out += [f"Seeds: {result['seeds']} (resampled: {result['resampled']})", ""]
    for a in result["attempts"]:
        k = len(a["dead"])
        out += [
            f"### Seed {a['seed']}: {a['verdict']}",
            "",
            f"- sampled {a['n']}, unverifiable {len(a['unverifiable'])}, scored {a['scored']}, dead {k}",
            f"- standard rate (dead / scored): {_pct(a['standard_rate'])}, "
            f"Wilson 95% upper {_pct(a['wilson_upper_standard'])} (pass: < 2% and < 5%)",
            f"- strict rate ((dead + unverifiable) / n): {_pct(a['strict_rate'])}, "
            f"Wilson 95% upper {_pct(a['wilson_upper_strict'])} (reported, not a gate)",
            f"- unverifiable share {len(a['unverifiable'])}/{a['n']} "
            f"(INCONCLUSIVE above {int(a['n'] * MAX_UNVERIFIABLE_SHARE)})",
            "",
            "| store | sampled | status counts |",
            "|---|---|---|",
        ]
        out += [f"| {s} | {a['strata'][s]} | {c} |" for s, c in a["per_store"].items()]
        out += ["", f"Dead ({k}):", ""]
        out += [
            f"- {r['status']} {r['url']}" + (f" -> {r['final_url']}" if r.get("final_url") else "")
            for r in a["dead"]
        ] or ["- none"]
        out += ["", f"Unverifiable ({len(a['unverifiable'])}):", ""]
        out += [f"- {r['reason']} {r['url']}" for r in a["unverifiable"]] or ["- none"]
        out.append("")
    return "\n".join(out)


def main(
    argv: list[str] | None = None,
    *,
    get: Callable[..., Any] | None = None,
    throttle: rf.DomainThrottle | None = None,
) -> int:
    """CLI entry (``make`` offline, ``check`` and ``gate`` on the runner)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--catalogue", required=True, type=Path)
    m.add_argument("--out", required=True, type=Path)
    ms = sub.add_parser("make-from-state")
    ms.add_argument("--state", required=True, type=Path)
    ms.add_argument("--prev-state", type=Path, default=None)
    ms.add_argument(
        "--carried-only",
        action="store_true",
        help=(
            "sample only rows with no verified in-stock refetch this run: those still carrying the "
            "seed content hash (kept from the served index, incl. fetched rows with no "
            "availability signal)"
        ),
    )
    ms.add_argument("--out", required=True, type=Path)
    c = sub.add_parser("check")
    c.add_argument("--sample", required=True, type=Path)
    c.add_argument("--out", required=True, type=Path)
    g = sub.add_parser("gate", help="launch gate: n=200 stratified links, verdict, exit 0/1/2")
    g.add_argument("--state", required=True, type=Path, help="the rolled-out build's index-state.npz")
    g.add_argument("--seed", type=int, default=SEED)
    g.add_argument("--resample-seed", type=int, default=None, help="default: seed + 1")
    g.add_argument("--n", type=int, default=GATE_N)
    g.add_argument("--build-id", default="", help="label recorded in the result")
    g.add_argument("--rollout-check", default="", help="how the build was shown rolled out (recorded)")
    g.add_argument(
        "--non-standard-n",
        action="store_true",
        help=f"allow n != {GATE_N}; the result is labelled NON-STANDARD, not the launch gate",
    )
    g.add_argument("--out-json", required=True, type=Path)
    g.add_argument("--out-md", required=True, type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "gate":
        if args.n < 1:
            print("gate error: --n must be >= 1", file=sys.stderr)
            return EXIT_ERROR
        if args.n != GATE_N and not args.non_standard_n:
            print(
                f"gate error: n={args.n} is not the pre-registered {GATE_N}; "
                "pass --non-standard-n to run it (labelled NON-STANDARD)",
                file=sys.stderr,
            )
            return EXIT_ERROR
        try:
            result = run_gate(
                args.state,
                args.seed,
                args.n,
                args.resample_seed,
                http_get=get or rf.urllib_get,
                throttle=throttle,
                min_gaps=slow_store_gaps(),
            )
        except Exception as exc:  # noqa: BLE001 - a crash must not read as FAIL (exit 1)
            print(f"gate error: {type(exc).__name__}: {exc}", file=sys.stderr)
            return EXIT_ERROR
        result["build_id"] = args.build_id
        result["rollout_check"] = args.rollout_check
        result["non_standard_n"] = args.n != GATE_N
        if result["non_standard_n"]:
            result["label"] = NON_STANDARD_LABEL
        args.out_json.write_text(json.dumps(result, indent=1), encoding="utf-8")
        md = gate_markdown(result, args.build_id, args.rollout_check)
        args.out_md.write_text(md, encoding="utf-8")
        print(md)
        return EXIT_CODES[result["verdict"]]
    if args.cmd == "make":
        args.out.write_text(json.dumps(make_sample(args.catalogue), indent=1), encoding="utf-8")
        return 0
    if args.cmd == "make-from-state":
        sample = make_sample_from_state(args.state, args.prev_state, carried_only=args.carried_only)
        args.out.write_text(json.dumps(sample, indent=1), encoding="utf-8")
        carried = sum(bool(x.get("carried_over")) for x in sample)
        print(f"sample from state: n={len(sample)} carried_over={carried}")
        if args.carried_only and not sample:
            print("no carried-over rows in the state (no seed): nothing to sample")
        return 0
    sample = json.loads(args.sample.read_text(encoding="utf-8"))
    report = check(
        sample, get or rf.urllib_get, throttle, min_gaps=slow_store_gaps()
    )
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    lines = ["| store | status counts |", "|---|---|"]
    lines += [f"| {s} | {c} |" for s, c in report["per_store"].items()]
    print(f"dead-link sample: n={report['n']} {report['status_counts']}")
    print(
        f"carried-over rows sampled: {report['carried_over_sampled']} "
        f"{report['status_counts_carried_over']}"
    )
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
