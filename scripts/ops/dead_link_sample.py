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
shows the final status. What counts as dead is defined once, in ``src/refresh/dead_links.py``: 404, 410,
or a redirect that ends on a page that is not a product page. Any other redirect is ``redirect_refused``
(not dead). Dead rates are reported raw and weighted by each store's share of the sampled population.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import urllib.robotparser
from collections import Counter
from collections.abc import Callable, Collection
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import refresh_feed as rf  # noqa: E402

from src.config.store_registry import (  # noqa: E402
    STORE_REGISTRY,
    public_stores,
    refreshable_stores,
)
from src.refresh import dead_links as dead  # noqa: E402
from src.refresh.delta import canonical_handle, handle_path  # noqa: E402

MAX_URLS = 40
# Most links one store gets, per sample (architect decision 1 of 2026-12-29). Together they are
# ``delta_fetch.SAMPLE_LINKS``, whose requests the fetch leaves unspent.
PER_STORE, PER_STORE_CARRIED = 1, 5
BUDGET_USED = "budget_used"  # a request the link needed did not fit the cap: not judged
# Cap of a store with no record in the run's fetch summary: the lowest budget the refresh gives any
# store (``delta_fetch.SLOW_STORE_REQUESTS``).
UNFETCHED_CAP = 40
RATE_LIMITED = ("429", "skipped_after_429")
SEED = 42  # project-wide determinism rule


def make_sample(catalogue: Path, n: int = MAX_URLS) -> list[dict[str, str]]:
    """Seeded sample: one served product per refreshable store first, then random fill up to ``n``."""
    import pandas as pd  # noqa: PLC0415

    df = pd.read_parquet(catalogue, columns=["article_id", "pdp_handle", "store"])
    df["store"] = df["store"].fillna("").astype(str).str.lower()
    df = df[df["store"].isin(public_stores() & refreshable_stores()) & df["pdp_handle"].notna()]
    return _stratified(df.drop_duplicates("article_id"), n)


def _stratified(df: Any, n: int, per_store: int = MAX_URLS) -> list[dict[str, str]]:
    """Seeded sample of a frame (article_id, pdp_handle, store[, carried_over]): one row per store
    first (stores in name order), then random fill up to ``n``, at most ``per_store`` rows of one
    store. Deterministic for a given frame."""
    if df.empty:
        return []
    first = df.groupby("store", group_keys=False).sample(n=1, random_state=SEED)
    first = first.sort_values("store").head(n)
    rest = df.drop(first.index)
    rest = rest.sample(frac=1, random_state=SEED)
    fill = rest[rest.groupby("store").cumcount() < per_store - 1].head(max(n - len(first), 0))
    population = df["store"].value_counts()
    out = []
    for r in [*first.itertuples(index=False), *fill.itertuples(index=False)]:
        dom = STORE_REGISTRY[r.store].domain
        item = {"store": r.store, "article_id": str(r.article_id),
                "url": f"https://{dom}/products/{handle_path(canonical_handle(str(r.pdp_handle)))}"}
        item["population"] = int(population[r.store])  # type: ignore[assignment]
        if hasattr(r, "carried_over"):
            item["carried_over"] = bool(r.carried_over)  # type: ignore[assignment]
        out.append(item)
    return out


def make_sample_from_state(
    state: Path, prev_state: Path | None = None, n: int = MAX_URLS, carried_only: bool = False
) -> list[dict[str, str]]:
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
    per_store = PER_STORE_CARRIED if carried_only else PER_STORE
    return _stratified(df.drop_duplicates("article_id"), n, per_store)


class RequestNotSentError(rf.NetworkError):
    """Raised instead of sending a request that would pass the store's cap."""


def rate_limited_stores(fetch: dict[str, Any], earlier: list[dict[str, Any]]) -> set[str]:
    """Stores that already answered 429 in this run, to the fetch or to an earlier sample. They
    asked us to stop, so nothing is sent to them again until the next run."""
    said_stop = {s["slug"] for s in fetch.get("stores", []) if s.get("http_429")}
    return said_stop | {
        r["store"] for report in earlier for r in report["rows"] if r["status"] in RATE_LIMITED
    }


def robots_of(fetch: dict[str, Any]) -> dict[str, str]:
    """Host -> robots.txt as the fetch read it in this run ("" when the host has none)."""
    return {h: t for s in fetch.get("stores", []) for h, t in s.get("robots_txt", {}).items()}


def requests_left(
    fetch: dict[str, Any], earlier: list[dict[str, Any]], caps: dict[str, int]
) -> dict[str, int]:
    """Requests each store has left in this run after the fetch and the earlier samples.

    One cap per store and run: robots.txt, redirect hops and every sample count. ``caps`` replaces
    the recorded budget of a store whose fetch was held back, never above ``requests_per_store``.
    A store known only from an earlier sample has ``UNFETCHED_CAP``; one that answered 429 has 0.
    """
    left = {
        r["store"]: min(UNFETCHED_CAP, int(fetch.get("requests_per_store", UNFETCHED_CAP)))
        for report in earlier
        for r in report["rows"]
    }
    for s in fetch.get("stores", []):
        cap = caps.get(s["slug"])
        budget = int(s["budget"]) if cap is None else min(cap, int(fetch["requests_per_store"]))
        left[s["slug"]] = budget - int(s["requests"])
    for report in earlier:
        for r in report["rows"]:
            left[r["store"]] -= int(r["requests"])
    for slug in rate_limited_stores(fetch, earlier):
        left[slug] = 0
    return {k: max(v, 0) for k, v in left.items()}


def check(
    sample: list[dict[str, str]],
    http_get: rf.HttpGet = rf.urllib_get,
    throttle: rf.DomainThrottle | None = None,
    skip_stores: Collection[str] = (),
    left: dict[str, int] | None = None,
    robots_txt: dict[str, str] | None = None,
    limit: int = MAX_URLS,
) -> dict[str, Any]:
    """GET every sampled URL politely; return per-store status counts and the dead ones.
    Nothing at all is sent to ``skip_stores`` (see ``rate_limited_stores``).

    ``left`` (see ``requests_left``) is a hard cap per store on everything sent here, robots.txt
    and redirect hops included; a store it does not name has ``UNFETCHED_CAP``. A link whose
    request does not fit is ``BUDGET_USED``: open, neither dead nor alive.
    ``robots_txt``: rules this run has already read (``robots_of``), not asked for again; what is read here is
    added to it, for the next call of the same run."""
    th = throttle or rf.DomainThrottle()
    headers = {"User-Agent": rf.USER_AGENT, "Accept": "text/html"}
    robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}
    for known_host, text in (robots_txt or {}).items():
        rules = urllib.robotparser.RobotFileParser()
        rules.parse(text.splitlines())
        robots[known_host] = rules
    stopped: set[str] = set()
    unreadable: set[str] = set()  # robots.txt answered 401/403/5xx or the network failed
    rows: list[dict[str, Any]] = []
    # of the current link, with any robots.txt it was the first to need
    sent: dict[str, Any] = {"requests": 0, "final_url": "", "stock": "", "product_id": ""}
    # by site: the bare host and its www alias are one store
    room = {
        rf.site_key(urlsplit(i["url"]).hostname or ""): (left or {}).get(i["store"], UNFETCHED_CAP)
        for i in sample
    }

    def get(url: str, domain: str) -> rf.HttpResponse | None:
        site = rf.site_key(domain)
        if room[site] < 1:
            raise RequestNotSentError("request budget used")
        room[site] -= 1
        sent["requests"] += 1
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
            stopped.add(domain)
            robots[domain] = None
        elif r is not None and r.status == 200:
            p = urllib.robotparser.RobotFileParser()
            p.parse(r.body.splitlines())
            robots[domain] = p
            if robots_txt is not None:
                robots_txt[domain] = r.body
        elif r is None or r.status >= 500 or r.status in (401, 403):
            # fail closed like the main fetcher: unknown rules are not permission
            unreadable.add(domain)
            robots[domain] = None
        else:
            robots[domain] = None  # 404 etc.: no robots.txt, nothing disallowed

    def fetch_status(url: str, domain: str) -> str:
        """GET ``url``. ``urllib_get`` no longer follows redirects, so each hop is checked here: it
        must stay on the store's site (bare host or www alias), https, and its host's robots.txt
        must be read and allow it; otherwise ``redirect_refused`` (not counted as dead). A 200
        reached through a redirect onto a page that is not a product page is dead."""
        site = rf.site_key(domain)
        for hop in range(rf.MAX_REDIRECTS + 1):
            host = urlsplit(url).hostname or domain
            resp = get(url, host)
            sent["final_url"] = url
            if resp is None:
                return "network_error"
            if resp.status == 429:
                stopped.update((domain, host))  # stop this site politely, never re-probe
                return "429"
            if resp.status not in rf.REDIRECT_STATUSES:
                kind = dead.product_path_kind(urlsplit(url).path)
                if hop and resp.status == 200 and kind != "product":
                    return f"{dead.REDIRECT_NON_PRODUCT}:{kind}"
                if resp.status == 200:
                    sent["stock"] = dead.page_stock(resp.body, url)
                    sent["product_id"] = dead.page_product_id(resp.body)
                return str(resp.status)
            url, _why = rf.redirect_target(url, resp.headers.get("location"), site)
            if not url:
                return "redirect_refused"
            host = urlsplit(url).hostname or domain
            read_robots(host, site)
            parser = robots[host]
            if host in stopped:
                stopped.add(domain)  # the same store: its other host said stop
                return "skipped_after_429"
            if host in unreadable or (
                parser is not None and not parser.can_fetch(rf.ROBOTS_TOKEN, url)
            ):
                return "redirect_refused"
        return "redirect_refused"  # more than MAX_REDIRECTS hops

    def judge(url: str, domain: str) -> str:
        """The link's status; ``RequestNotSentError`` when a request it needs does not fit."""
        read_robots(domain, rf.site_key(domain))
        parser = robots[domain]
        if domain in stopped:
            return "skipped_after_429"
        if domain in unreadable:
            return "robots_unreadable"
        if parser is not None and not parser.can_fetch(rf.ROBOTS_TOKEN, url):
            return "robots_disallow"
        return fetch_status(url, domain)

    for item in sample[:limit]:
        domain = item["url"].split("/")[2]
        sent.update(requests=0, final_url="", stock="", product_id="")
        status = BUDGET_USED
        if domain in stopped or item["store"] in skip_stores:
            status = "skipped_after_429"
        else:
            with contextlib.suppress(RequestNotSentError):
                status = judge(item["url"], domain)
        rows.append({**item, "status": status, **sent})
    per_store: dict[str, dict[str, int]] = {}
    for row in rows:
        per_store.setdefault(row["store"], Counter())[row["status"]] += 1  # type: ignore[arg-type]
    carried = [r for r in rows if r.get("carried_over")]
    sold_out = Counter(r["store"] for r in rows if r["stock"] == dead.SOLD_OUT)
    return {
        "n": len(rows),
        "carried_over_sampled": len(carried),
        "status_counts_carried_over": dict(Counter(r["status"] for r in carried)),
        "status_counts": dict(Counter(r["status"] for r in rows)),
        "per_store": {k: dict(v) for k, v in sorted(per_store.items())},
        # live pages of products nobody can buy now: never dead, always reported on their own
        "sold_out": sum(sold_out.values()),
        "sold_out_per_store": dict(sorted(sold_out.items())),
        "stock_unknown": sum(r["stock"] == dead.STOCK_UNKNOWN for r in rows),
        "dead": [r for r in rows if dead.outcome(r["status"]) == dead.DEAD],
        "dead_rate": dead.dead_rates(rows),
        "rows": rows,
    }


def main(argv: list[str] | None = None, *, get: Callable[..., Any] | None = None) -> int:
    """CLI entry (``make`` offline, ``check`` on the runner)."""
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
    c.add_argument(
        "--fetch-summary", type=Path,
        help="fetch.json: its requests count against each store's cap; skip stores that answered 429",
    )
    c.add_argument(
        "--earlier", action="append", default=[], type=Path,
        help="report of an earlier sample of this run: same two effects",
    )
    args = ap.parse_args(argv)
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
    read = [
        json.loads(f.read_text(encoding="utf-8")) if f else {}
        for f in (args.fetch_summary, *args.earlier)
    ]
    skip = rate_limited_stores(read[0], read[1:])
    # a store the fetch did not visit: the run's own limit still binds it
    unvisited = min(UNFETCHED_CAP, int(read[0].get("requests_per_store", UNFETCHED_CAP)))
    left = {i["store"]: unvisited for i in sample} | requests_left(read[0], read[1:], {})
    report = check(
        sample,
        skip_stores=skip,
        left=left,
        robots_txt=robots_of(read[0]),
        http_get=get or rf.urllib_get,
    )
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    lines = ["| store | status counts |", "|---|---|"]
    lines += [f"| {s} | {c} |" for s, c in report["per_store"].items()]
    print(f"dead-link sample: n={report['n']} {report['status_counts']}")
    print(f"dead rate of the judged links: {report['dead_rate']}")
    print(
        f"sold out (not dead): {report['sold_out']} {report['sold_out_per_store']}; "
        f"pages that do not say: {report['stock_unknown']}"
    )
    print(
        f"carried-over rows sampled: {report['carried_over_sampled']} "
        f"{report['status_counts_carried_over']}"
    )
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
