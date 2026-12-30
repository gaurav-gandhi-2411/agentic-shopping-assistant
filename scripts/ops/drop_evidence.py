"""Evidence for the drops of triggered stores (docs/ops/first-gated-rollout.md, section 5.4).

Runs after the fetch and before the build. For every store of the run whose sitemap was read
completely it finds the drop candidates with the builder's own functions. When a trigger holds, it
draws a fixed-seed sample of them once (40, or all when there are fewer) and asks as many of its links as
the store's request cap still allows. The rest waits for a later run: the file written here is read back
with ``--evidence-in``. The builder decides from it; this script drops nothing.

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
import random
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parents[1])):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dead_link_sample as dl  # noqa: E402
import refresh_feed as rf  # noqa: E402
from incremental_build import load_pages_latest, load_sitemap_handles  # noqa: E402

from src.config.store_registry import STORE_REGISTRY  # noqa: E402
from src.refresh import drop_rule  # noqa: E402
from src.refresh import incremental as inc  # noqa: E402
from src.refresh import state as st  # noqa: E402
from src.refresh.dead_links import SOLD_OUT  # noqa: E402
from src.refresh.delta import canonical_handle, handle_path  # noqa: E402

GAP_S = 3.0  # the slow stores' gap, used for every store here
# The link's own page was not asked for: it stays open and no try is counted.
NOT_SENT = frozenset({dl.BUDGET_USED, "skipped_after_429", "robots_unreadable", "robots_disallow"})


def candidates_of(
    fetch: dict[str, Any], raw_dir: Path, held: dict[str, dict[str, str]]
) -> dict[str, tuple[int, set[str]]]:
    """Per store with a complete listing: how many products it lists, and the drop candidates."""
    out = {}
    for s in fetch["stores"]:
        slug = s["slug"]
        if not s.get("sitemap_complete") or not inc.children_complete(s.get("sitemap_children")):
            continue
        handles = load_sitemap_handles(raw_dir, slug)
        if not handles or not held.get(slug):
            continue
        listed = frozenset(map(canonical_handle, handles))
        fetched = {
            str(p.get("id")): canonical_handle(str(p.get("handle") or ""))
            for p in load_pages_latest(raw_dir, slug)
        }
        out[slug] = len(listed), inc.drop_candidates(held[slug], listed, fetched)
    return out


def draw(pool: set[str], handles: dict[str, str]) -> dict[str, Any]:
    """A new sample: the same links for the same candidates, whatever their order."""
    ids = sorted(pool)
    picked = random.Random(dl.SEED).sample(ids, min(drop_rule.SAMPLE_SIZE, len(ids)))  # noqa: S311
    links = [
        {"article_id": i, "handle": handles[i], "status": "", "tries": 0, "at": ""} for i in picked
    ]
    return {"candidates": ids, "links": links}


def collect(
    fetch: dict[str, Any],
    raw_dir: Path,
    base_rows: list[tuple[str, str, str, dict]],
    evidence: dict[str, dict[str, Any]],
    now: Callable[[], datetime],
    http_get: rf.HttpGet = rf.urllib_get,
    throttle: rf.DomainThrottle | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """The updated evidence of every store, and a report: ``rows`` as in ``dl.check`` (their requests
    count for the later samples) and one line per triggered store."""
    held: dict[str, dict[str, str]] = {}
    for store, aid, _hash, row in base_rows:
        held.setdefault(store, {})[str(aid)] = inc.row_handle(row)
    out = dict(evidence)
    judged: dict[str, tuple[list[str], int, set[str]]] = {}
    asked: list[dict[str, Any]] = []
    for slug, (listed, pool) in candidates_of(fetch, raw_dir, held).items():
        old = evidence.get(slug) or {}
        previous, sample = old.get("previous_listed"), old.get("sample")
        why = drop_rule.triggers(len(held[slug]), listed, previous, len(pool))
        sample = drop_rule.carry_sample(sample, pool, now())
        # Not moved by a fall. The builder moves it when it publishes the drops.
        out[slug] = {
            "previous_listed": drop_rule.next_previous(previous, listed, executed=False, candidates=len(pool)),
            "sample": sample if why else None,  # a store without a trigger leaves the rule
        }
        if not why or not pool:
            continue
        if sample is None:
            sample = draw(pool, held[slug])
        out[slug]["sample"] = sample
        judged[slug] = why, listed, pool
        if drop_rule.verdict(sample, pool, now()) != drop_rule.OPEN:
            continue  # it has its result, which stands until it expires
        asked += [
            {
                "store": slug,
                "article_id": x["article_id"],
                "url": f"https://{STORE_REGISTRY[slug].domain}/products/{handle_path(x['handle'])}",
            }
            for x in sample["links"]
            if drop_rule.is_open(x) and x["article_id"] in pool
        ]
    left = dl.requests_left(fetch, [], {})
    for s in fetch["stores"]:
        left[s["slug"]] = max(left[s["slug"]] - int(s.get("reserved", 0)), 0)
    at = now().isoformat()  # before the first request: evidence never looks younger than it is
    report = dl.check(
        asked,
        http_get,
        throttle or rf.DomainThrottle(1.0 / GAP_S),
        skip_stores=dl.rate_limited_stores(fetch, []),
        left=left,
        robots_txt=dl.robots_of(fetch),
        limit=len(asked),
    )
    answers = {(r["store"], r["article_id"]): r["status"] for r in report["rows"]}
    sold_out = {(r["store"], r["article_id"]) for r in report["rows"] if r["stock"] == SOLD_OUT}
    stores = []
    for slug, (why, listed, pool) in judged.items():
        sample = out[slug]["sample"]
        links = []
        for x in sample["links"]:
            status = answers.get((slug, x["article_id"]), dl.BUDGET_USED)
            sent = status not in NOT_SENT
            if sent:
                x = {**x, "status": status, "tries": x["tries"] + 1, "at": at}
                if (slug, x["article_id"]) in sold_out:
                    x["sold_out"] = True
            links.append(x)
        sample = {**sample, "links": links}
        verdict = drop_rule.verdict(sample, pool, now())
        # A sample nobody was asked about yet has no age: the next run draws from its own candidates.
        out[slug]["sample"] = sample if any(x["at"] for x in links) else None
        stores.append(
            {
                "store": slug,
                "triggers": why,
                "held": len(held[slug]),
                "listed": listed,
                "previous_listed": out[slug]["previous_listed"],
                "candidates": len(pool),
                "sampled": len(links),
                "open": sum(drop_rule.is_open(x) for x in links),
                "dead_needed": drop_rule.dead_needed(len(sample["candidates"])),
                "statuses": dict(sorted(dl.Counter(x["status"] or "open" for x in links).items())),
                "sold_out": sum(bool(x.get("sold_out")) for x in links),  # live pages, not dead
                "verdict": verdict,
            }
        )
    return out, {"seed": dl.SEED, "stores": stores, "rows": report["rows"]}


def to_markdown(report: dict[str, Any]) -> str:
    """One line per triggered store."""
    lines = [
        "| store | triggers | held | listed | last count | candidates | sampled | still open "
        "| dead needed | answers | sold out (not dead) | verdict |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {s['store']} | {', '.join(s['triggers'])} | {s['held']} | {s['listed']} "
        f"| {s['previous_listed']} | {s['candidates']} | {s['sampled']} | {s['open']} "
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
