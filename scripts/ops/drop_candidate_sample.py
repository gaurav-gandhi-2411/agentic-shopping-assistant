"""Dead-link sample of the DROP CANDIDATES of one refresh run (rehearsal evidence, report only).

The two samples of ``dead_link_sample.py`` draw from the built state, so a dropped row can never be in
them. This one draws from the rows the sitemap no longer lists: seed rows whose handle is absent from the
store's complete sitemap of this run and that were not fetched in it, whether the build dropped them or
refused the drop (a store below the 0.8 floor).

    python scripts/ops/drop_candidate_sample.py --seed seed/index-state.npz --raw-dir raw \
        --fetch-summary fetch.json --quota theamethyststore=15 --quota jadeblue=8 \
        --earlier dead_links.json --earlier dead_links_carried.json --out dead_links_dropped.json

Politeness: the refresh's per-store request budget stays the cap for the WHOLE run. Requests already used by
the fetch and by the earlier samples are subtracted, redirect hops count, and what does not fit is not sent.
A store whose fetch was held back with ``--store-override`` records that lower budget; ``--cap SLUG=N``
names its normal one, never above the run's ``requests_per_store``.
A store that answered 429 earlier in the run is not contacted again.
One request per 3 s per domain (the slow stores' gap); robots.txt and stop-on-429 as in ``dl.check``.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parents[1])):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dead_link_sample as dl  # noqa: E402
import refresh_feed as rf  # noqa: E402
from incremental_build import load_pages_latest, load_sitemap_handles  # noqa: E402

from src.config.store_registry import STORE_REGISTRY  # noqa: E402
from src.refresh import state as st  # noqa: E402

GAP_S = 3.0  # the slow stores' gap, used for every store here
DEAD = ("404", "410")  # docs/ops/first-gated-rollout.md, section 3
RATE_LIMITED = ("429", "skipped_after_429")
BUDGET_USED = "budget_used"


def candidates(
    seed: Path, raw_dir: Path, fetch: dict[str, Any], slugs: list[str]
) -> dict[str, Any]:
    """Per store: the candidate rows as ``(article_id, handle)``, or None when its sitemap was not
    read completely in this run (nothing can be called absent then)."""
    complete = {s["slug"] for s in fetch["stores"] if s.get("sitemap_complete")}
    out: dict[str, Any] = dict.fromkeys(slugs)
    listed: dict[str, frozenset[str]] = {}
    fetched: dict[str, set[str]] = {}
    for slug in slugs:
        handles = load_sitemap_handles(raw_dir, slug) if slug in complete else None
        if handles:
            listed[slug], out[slug] = handles, []
            fetched[slug] = {str(p.get("id")) for p in load_pages_latest(raw_dir, slug)}
    for store, aid, _hash, row in st.read_rows_light(seed):
        handle = row.get("pdp_handle")
        if store in listed and handle and handle not in listed[store]:
            if str(aid) not in fetched[store]:
                out[store].append((str(aid), str(handle)))
    return out


def requests_left(
    fetch: dict[str, Any], earlier: list[dict[str, Any]], caps: dict[str, int]
) -> dict[str, int]:
    """Requests each store has left in this run after the fetch and the earlier samples."""
    budget = {s["slug"]: int(s["budget"]) for s in fetch["stores"]}
    for slug, cap in caps.items():
        budget[slug] = min(cap, int(fetch["requests_per_store"]))
    left = {s["slug"]: budget[s["slug"]] - int(s["requests"]) for s in fetch["stores"]}
    for s in fetch["stores"]:
        if s.get("http_429"):  # a store that asked us to stop is left alone for the whole run
            left[s["slug"]] = 0
    for report in earlier:
        for row in report["rows"]:
            if row["store"] in left:
                left[row["store"]] -= int(row["requests"])  # redirect hops included
                if row["status"] in RATE_LIMITED:
                    left[row["store"]] = 0
    return {k: max(v, 0) for k, v in left.items()}


def draw(rows: dict[str, Any], quota: dict[str, int], left: dict[str, int]) -> list[dict[str, str]]:
    """Seeded sample: up to ``quota`` rows per store, never more than its requests left."""
    out = []
    for slug, want in quota.items():
        pool = sorted(rows.get(slug) or [])
        n = min(want, left.get(slug, 0), len(pool))
        for aid, handle in random.Random(dl.SEED).sample(pool, n):  # noqa: S311 - not security
            url = f"https://{STORE_REGISTRY[slug].domain}/products/{handle}"
            out.append({"store": slug, "article_id": aid, "url": url})
    return out


def run(
    sample: list[dict[str, str]],
    left: dict[str, int],
    http_get: rf.HttpGet = rf.urllib_get,
    throttle: rf.DomainThrottle | None = None,
) -> dict[str, Any]:
    """``dl.check`` with a hard cap per store; robots.txt is outside the budget, as in the fetch."""
    room = {rf.site_key(str(STORE_REGISTRY[s].domain)): n for s, n in left.items()}
    capped: set[str] = set()

    def get(url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        parts = urlsplit(url)
        site = rf.site_key(parts.hostname or "")
        if parts.path != "/robots.txt":
            if room.get(site, 0) < 1:
                capped.add(url)
                raise rf.NetworkError("request budget used")
            room[site] -= 1
        return http_get(url, headers, timeout)

    report = dl.check(sample, get, throttle or rf.DomainThrottle(1.0 / GAP_S))
    for row in report["rows"]:
        if row["status"] == "network_error" and row["final_url"] in capped:
            row["status"] = BUDGET_USED
            row["requests"] -= 1  # the blocked one was not sent
    return report


def summarise(
    report: dict[str, Any], rows: dict[str, Any], quota: dict[str, int], left: dict[str, int]
) -> list[dict[str, Any]]:
    """One line per store: candidates, asked for, sampled, dead, alive, unverifiable."""
    out = []
    for slug, want in quota.items():
        got = Counter(r["status"] for r in report["rows"] if r["store"] == slug)
        dead, alive = sum(got[s] for s in DEAD), got["200"]
        pool = rows.get(slug)
        out.append(
            {
                "store": slug,
                "candidates": None if pool is None else len(pool),
                "wanted": want,
                "requests_left": left.get(slug, 0),
                "sampled": got.total(),
                "dead": dead,
                "alive": alive,
                "unverifiable": got.total() - dead - alive,
                "statuses": dict(got),
            }
        )
    return out


def _pairs(specs: list[str]) -> dict[str, int]:
    """``["slug=15", ...]``; ValueError for an unknown or repeated store or a bad number."""
    out: dict[str, int] = {}
    for spec in specs:
        slug, _, n = spec.partition("=")
        if slug not in STORE_REGISTRY or not n.isdigit() or int(n) < 1 or slug in out:
            raise ValueError(f"{spec!r}: expected SLUG=N with a known store, each store once")
        out[slug] = int(n)
    return out


def parse_quota(specs: list[str]) -> dict[str, int]:
    """The links wanted per store, at most ``dl.MAX_URLS`` in all (else ValueError)."""
    out = _pairs(specs)
    if sum(out.values()) > dl.MAX_URLS:
        raise ValueError(f"at most {dl.MAX_URLS} links in all")
    return out


def main(argv: list[str] | None = None, *, get: Callable[..., Any] | None = None) -> int:
    """CLI entry. 0 = sampled (whatever the links answered), 2 = bad input."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", required=True, type=Path)
    ap.add_argument("--raw-dir", required=True, type=Path)
    ap.add_argument("--fetch-summary", required=True, type=Path)
    ap.add_argument("--quota", required=True, action="append", metavar="SLUG=N")
    ap.add_argument("--cap", action="append", default=[], metavar="SLUG=N")
    ap.add_argument("--earlier", action="append", type=Path, default=[])
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    try:
        quota = parse_quota(a.quota)
        fetch = json.loads(a.fetch_summary.read_text(encoding="utf-8"))
        # A missing earlier report means its requests are unknown: refuse rather than overspend.
        earlier = [json.loads(p.read_text(encoding="utf-8")) for p in a.earlier]
        rows = candidates(a.seed, a.raw_dir, fetch, list(quota))
        left = requests_left(fetch, earlier, _pairs(a.cap))
    except (OSError, ValueError, KeyError, TypeError, st.StateError) as exc:
        print(f"bad input: {type(exc).__name__}: {str(exc)[:200]}", file=sys.stderr)
        return 2
    report = run(draw(rows, quota, left), left, **({"http_get": get} if get else {}))
    stores = summarise(report, rows, quota, left)
    a.out.write_text(
        json.dumps({"seed": dl.SEED, "stores": stores, "rows": report["rows"]}, indent=1) + "\n",
        encoding="utf-8",
    )
    print(
        "| store | drop candidates | wanted | requests left | sampled | dead | alive | unverifiable |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for s in stores:
        n = "sitemap not complete" if s["candidates"] is None else s["candidates"]
        print(
            f"| {s['store']} | {n} | {s['wanted']} | {s['requests_left']} | {s['sampled']} "
            f"| {s['dead']} | {s['alive']} | {s['unverifiable']} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
