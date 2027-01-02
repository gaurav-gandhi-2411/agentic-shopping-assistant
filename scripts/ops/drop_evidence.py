"""Evidence for the drops of triggered stores (docs/ops/first-gated-rollout.md, sections 5.4 and 5.7).

Runs after the fetch and before the build. For every store of the run whose sitemap was read
completely it finds the drop candidates with the builder's own functions. When a trigger holds, it first
reads the store's feed to its end, which shows the products that only have a new address. Then it draws a
fixed-seed sample of the rest and asks as many of its links as the store's request cap still allows; in a mixed
store every candidate is asked in turn. What does not fit waits for a later run: the file written here is
read back with ``--evidence-in``. The builder decides from it; this script drops nothing.

    python scripts/ops/drop_evidence.py --base-state prev/index-state.npz --raw-dir raw \
        --fetch-summary fetch.json [--evidence-in earlier/drop-evidence.json] \
        --evidence-out drop-evidence.json --out dead_links_evidence.json

Politeness: one hard cap per store and run (robots.txt, sitemap, fetch, samples, redirect hops). What the
fetch used and what is set aside for the run's other samples is not available here. A store that answered
429 is not contacted. One request per 3 s per domain.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parents[1])):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dead_link_sample as dl  # noqa: E402
import feed_pages  # noqa: E402
import refresh_feed as rf  # noqa: E402
from incremental_build import load_pages_latest, load_sitemap_handles  # noqa: E402

from src.config.store_registry import STORE_REGISTRY  # noqa: E402
from src.refresh import drop_rule  # noqa: E402
from src.refresh import incremental as inc  # noqa: E402
from src.refresh import state as st  # noqa: E402
from src.refresh import unlisted as ul  # noqa: E402
from src.refresh.dead_links import SOLD_OUT  # noqa: E402
from src.refresh.delta import canonical_handle, handle_path  # noqa: E402

GAP_S = 3.0  # the slow stores' gap, used for every store here
# The link's own page was not asked for: it stays open and no try is counted.
NOT_SENT = frozenset({dl.BUDGET_USED, "skipped_after_429", "robots_unreadable", "robots_disallow"})


def listing_of(store: dict[str, Any], raw_dir: Path) -> frozenset[str] | None:
    """The canonical handles of the store's complete sitemap, or None."""
    if not store.get("sitemap_complete") or not inc.children_complete(store.get("sitemap_children")):
        return None
    handles = load_sitemap_handles(raw_dir, store["slug"])
    return frozenset(map(canonical_handle, handles)) if handles else None


def _handle_in(url: str) -> str:
    """The product handle of a product page's address, "" for any other page."""
    path = unquote(urlsplit(url).path)
    if "/products/" not in path:
        return ""
    return canonical_handle(path.split("/products/", 1)[1].strip("/"))


def collect(
    fetch: dict[str, Any],
    raw_dir: Path,
    base_rows: list[tuple[str, str, str, dict]],
    evidence: dict[str, dict[str, Any]],
    now: Callable[[], datetime],
    http_get: rf.HttpGet = rf.urllib_get,
    throttle: rf.DomainThrottle | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """The updated evidence of every store, and a report: ``rows``, one per link or feed page asked (their
    requests count for the later samples), and one line per triggered store."""
    held: dict[str, dict[str, str]] = {}
    for store, aid, _hash, row in base_rows:
        held.setdefault(store, {})[str(aid)] = inc.row_handle(row)
    left = dl.requests_left(fetch, [], {})
    for s in fetch["stores"]:
        left[s["slug"]] = max(left[s["slug"]] - int(s.get("reserved", 0)), 0)
    limited = dl.rate_limited_stores(fetch, [])
    run = _Run(
        raw_dir, now, http_get, throttle or rf.DomainThrottle(1.0 / GAP_S), dl.robots_of(fetch), left, limited
    )
    out, stores = dict(evidence), []
    for s in fetch["stores"]:
        slug = s["slug"]
        listed = listing_of(s, raw_dir)
        if listed is None or not held.get(slug):
            continue
        out[slug], line = run.store(s, held[slug], listed, evidence.get(slug) or {})
        if line:
            stores.append(line)
    return out, {"seed": ul.SEED, "stores": stores, "rows": run.rows}


@dataclass
class _Run:
    """One evidence step: what it may still send, and what it sent."""

    raw_dir: Path
    now: Callable[[], datetime]
    http_get: rf.HttpGet
    throttle: rf.DomainThrottle
    robots_txt: dict[str, str]
    left: dict[str, int]
    limited: set[str]  # stores that answered 429: nothing is sent to them any more
    rows: list[dict[str, Any]] = field(default_factory=list)

    def sent(self, slug: str, rows: list[dict[str, Any]]) -> None:
        self.rows += rows
        self.left[slug] -= sum(int(r["requests"]) for r in rows)
        if any(r["status"] in dl.RATE_LIMITED for r in rows):
            self.limited.add(slug)
            self.left[slug] = 0

    def store(
        self, fetched: dict[str, Any], held: dict[str, str], listed: frozenset[str], old: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """The new evidence of one store and its line of the report (None when no trigger holds)."""
        slug, previous = fetched["slug"], old.get("previous_listed")
        absent = {a for a, h in held.items() if h and h not in listed}
        products = feed_pages.seen_in(load_pages_latest(self.raw_dir, slug))
        entry = {**old, "sample": old.get("sample")}
        if feed_pages.read_by_the_fetch(fetched) and not ul.feed_read(entry, self.now()):
            feed = {**feed_pages.start(self.now()), "done": self.now().isoformat()}
            entry["feed"] = feed_pages.note(feed, products, absent, self.now())
        found = ul.resolve(held, listed, products, entry, self.now())

        def why() -> list[str]:
            would_go = len(found.candidates | found.sold_out)
            return drop_rule.triggers(len(held), len(listed), previous, would_go)

        if why() and found.candidates and not ul.feed_read(entry, self.now()):
            entry["feed"], rows, seen = feed_pages.read_on(
                slug, entry.get("feed"), absent, self.raw_dir, self.http_get, self.throttle,
                self.robots_txt, 0 if slug in self.limited else self.left[slug], self.now,
            )  # fmt: skip
            self.sent(slug, rows)
            products.update(seen)
            found = ul.resolve(held, listed, products, entry, self.now())
        triggers = why()
        pool = found.candidates
        # Not moved by a fall. The builder moves it when it publishes the drops.
        entry["previous_listed"] = drop_rule.next_previous(
            previous, len(listed), executed=False, candidates=len(pool | found.sold_out)
        )
        entry["kept"] = {
            a: at for a, at in (entry.get("kept") or {}).items() if a in found.kept or a in found.renamed
        }
        if "feed" in entry:  # nothing is remembered about rows that are listed again or gone
            entry["feed"] = feed_pages.note(entry["feed"], {}, absent, self.now())
        if not triggers:
            # A store without a trigger leaves the rule (section 5.2). What it verified as live stays known for its
            # 30 days (section 5.7), the rest of what the feed showed does not.
            entry["sample"] = None
            entry.pop("feed", None)
            return _tidy(entry), None
        entry["sample"] = self._continued(entry["sample"], found)
        said = drop_rule.NONE
        if pool and ul.feed_read(entry, self.now()):
            if entry["sample"] and not ul.is_new(entry["sample"]):
                said = self._ask_old(slug, entry, found)
            else:
                said = self._ask(slug, entry, held, listed, products, pool)
        elif pool:
            said = ul.FEED_NOT_READ
        line = self._line(slug, triggers, held, listed, entry, found, said)
        if entry["sample"] and not any(x["at"] for x in entry["sample"]["links"]):
            entry["sample"] = None  # it has no age: the next run draws from its own candidates
        return _tidy(entry), line if pool else None

    def _continued(self, sample: dict[str, Any] | None, found: ul.Unlisted) -> dict[str, Any] | None:
        if ul.is_new(sample):
            return ul.carry(sample, found, self.now())
        # Drawn under section 5.4: a result that passed stands and an open one is finished under that rule. One that
        # failed or expired makes room for a sample under section 5.7.
        rows = found.candidates | found.sold_out
        sample = drop_rule.carry_sample(sample, rows, self.now())
        if sample and drop_rule.verdict(sample, rows, self.now()) == drop_rule.FAILED:
            return None
        return sample

    def _check(self, slug: str, links: list[tuple[str, str]]) -> list[dict[str, Any]]:
        """Ask the links (article id, handle) that fit; one row per link."""
        domain = STORE_REGISTRY[slug].domain
        report = dl.check(
            [
                {"store": slug, "article_id": a, "url": f"https://{domain}/products/{handle_path(h)}"}
                for a, h in links
            ],
            self.http_get,
            self.throttle,
            skip_stores=self.limited,
            left=self.left,
            robots_txt=self.robots_txt,
            limit=len(links),
        )
        rows: list[dict[str, Any]] = report["rows"]
        self.sent(slug, rows)
        return rows

    def _ask_old(self, slug: str, entry: dict[str, Any], found: ul.Unlisted) -> str:
        """Finish a sample drawn under section 5.4."""
        sample, pool = entry["sample"], found.candidates | found.sold_out
        at = self.now().isoformat()
        if drop_rule.verdict(sample, pool, self.now()) == drop_rule.OPEN:
            ask = [
                (x["article_id"], x["handle"])
                for x in sample["links"]
                if drop_rule.is_open(x) and x["article_id"] in pool
            ]
            answers = {r["article_id"]: r for r in self._check(slug, ask)}
            links = []
            for x in sample["links"]:
                r = answers.get(x["article_id"])
                if r and r["status"] not in NOT_SENT:
                    x = {**x, "status": r["status"], "tries": x["tries"] + 1, "at": at}
                    if r["stock"] == SOLD_OUT:
                        x["sold_out"] = True
                links.append(x)
            entry["sample"] = sample = {**sample, "links": links}
        return drop_rule.verdict(sample, pool, self.now())

    def _ask(
        self,
        slug: str,
        entry: dict[str, Any],
        held: dict[str, str],
        listed: frozenset[str],
        products: dict[str, tuple[str, bool | None]],
        pool: set[str],
    ) -> str:
        """Ask on under section 5.7: the sample, the replacements of late renames, and in a mixed store the rest."""
        entry["sample"] = entry["sample"] or ul.new_sample(pool)
        seen = (entry.get("feed") or {}).get("seen") or {}
        ids = {v[0]: a for a, v in seen.items()} | {h: a for a, (h, _stock) in products.items()}
        asked: set[str] = set()  # an unverifiable link gets its retry in a later run
        while True:
            said = ul.settle(entry, pool, self.now())
            sample = entry["sample"]
            if sample is None or said in (drop_rule.PASSED, ul.KEPT):
                return said
            room = self.left[slug]
            links = [(a, held[a]) for a in ul.to_ask(sample, pool) if a not in asked][: max(room, 0)]
            if not links or slug in self.limited:
                return said
            at = self.now().isoformat()  # before the requests: evidence never looks younger than it is
            asked |= {a for a, _ in links}
            for r in self._check(slug, links):
                if r["status"] in NOT_SENT:
                    continue
                aid = r["article_id"]
                outcome, new = ul.link_outcome(r, held[aid], _handle_in(r["final_url"]), listed, ids)
                before = next((x for x in sample["links"] if x["article_id"] == aid), None)
                sample["links"] = [x for x in sample["links"] if x["article_id"] != aid] + [
                    {
                        "article_id": aid, "handle": held[aid], "status": r["status"],
                        "tries": (before["tries"] if before else 0) + 1, "at": at,
                        "outcome": outcome, "new_handle": new,
                        **({"sold_out": True} if r["stock"] == SOLD_OUT else {}),  # reported on its own
                    }
                ]  # fmt: skip

    def _line(
        self,
        slug: str,
        triggers: list[str],
        held: dict[str, str],
        listed: frozenset[str],
        entry: dict[str, Any],
        found: ul.Unlisted,
        said: str,
    ) -> dict[str, Any]:
        sample = entry["sample"]
        links = sample["links"] if sample else []
        new = ul.is_new(sample)
        still = ul.to_ask(sample, found.candidates) if new else [x for x in links if drop_rule.is_open(x)]
        feed = entry.get("feed") or {"done": "", "next_page": 1}
        size = len(ul.drawn(sample, found.candidates)) if new else len(sample["candidates"]) if sample else 0
        return {
            "store": slug,
            "triggers": triggers,
            "held": len(held),
            "listed": len(listed),
            "previous_listed": entry["previous_listed"],
            "renamed": len(found.renamed),
            "feed_sold_out": len(found.sold_out),
            "kept": len(entry.get("kept") or {}),
            "candidates": len(found.candidates),
            "feed": "read" if feed["done"] else f"page {feed['next_page']} next",
            "sampled": len(links),
            "open": len(still),
            "dead_needed": drop_rule.dead_needed(size),
            "statuses": dict(
                sorted(dl.Counter((x.get("outcome") or x["status"] or "open") for x in links).items())
            ),
            "sold_out": sum(bool(x.get("sold_out")) for x in links),
            "verdict": said,
        }


def _tidy(entry: dict[str, Any]) -> dict[str, Any]:
    """Without the optional fields that say nothing."""
    return {k: v for k, v in entry.items() if k in ("previous_listed", "sample") or v}


def to_markdown(report: dict[str, Any]) -> str:
    """One line per triggered store."""
    lines = [
        "| store | triggers | held | listed | last count | renamed | sold out in the feed | kept, unlisted "
        "| candidates | feed | asked | still open | needed | answers | sold out (page) | verdict |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {s['store']} | {', '.join(s['triggers'])} | {s['held']} | {s['listed']} "
        f"| {s['previous_listed']} | {s['renamed']} | {s['feed_sold_out']} | {s['kept']} "
        f"| {s['candidates']} | {s['feed']} | {s['sampled']} | {s['open']} "
        f"| {s['dead_needed']} | {s['statuses']} | {s['sold_out']} | {s['verdict']} |"
        for s in report["stores"]
    ]
    return "\n".join(lines) if report["stores"] else "No store needs corroboration."


def main(argv: list[str] | None = None, *, get: Callable[..., Any] | None = None) -> int:
    """CLI entry. 0 = evidence written (whatever the links answered), 2 = bad input."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-state", required=True, type=Path)
    ap.add_argument("--raw-dir", required=True, type=Path)
    ap.add_argument("--fetch-summary", required=True, type=Path)
    ap.add_argument("--evidence-in", type=Path, default=None)
    ap.add_argument("--evidence-out", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    try:
        fetch = json.loads(a.fetch_summary.read_text(encoding="utf-8"))
        rows = st.read_rows_light(a.base_state)
        saved, damaged = drop_rule.read_evidence(a.evidence_in) if a.evidence_in else ({}, [])
        lost = STORE_REGISTRY if drop_rule.EVERY_STORE in damaged else damaged
        evidence = drop_rule.with_counts(saved, st.read_store_meta(a.base_state), lost)
        found, report = collect(
            fetch,
            a.raw_dir,
            rows,
            evidence,
            lambda: datetime.now(timezone.utc),
            **({"http_get": get} if get else {}),
        )
    except (OSError, ValueError, KeyError, TypeError, st.StateError) as exc:
        print(f"bad input: {type(exc).__name__}: {str(exc)[:200]}", file=sys.stderr)
        return 2
    drop_rule.write_evidence(found, a.evidence_out, damaged)
    if damaged:  # the workflow opens an issue from the file (src.refresh.sitemap_alert --evidence)
        print(f"::warning::drop evidence unreadable, collected again: {', '.join(damaged)}")
    a.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(to_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
