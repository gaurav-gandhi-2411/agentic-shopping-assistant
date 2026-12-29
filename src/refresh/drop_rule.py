"""When rows that left a store's sitemap may be dropped: the pure rule, no I/O.

docs/ops/first-gated-rollout.md, sections 5.1 to 5.4. A store drops its candidates on absence from
the complete sitemap alone, unless one of three triggers holds. Then a fixed-seed sample of the
candidates must first show that they are really dead. The evidence of a store may be collected over
several runs::

    {"previous_listed": int | None,        # the last listed count, frozen while a fall is unexplained
     "sample": None | {"candidates": [article_id, ...],     # every candidate when it was drawn
                       "links": [{"article_id", "handle", "status", "tries", "at"}, ...]}}

``status`` is "" until a link got an answer; ``at`` is when it was last asked.
"""

from __future__ import annotations

import json
from collections.abc import Collection
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from src.refresh import dead_links

LISTED_FLOOR_PERCENT = 80
CANDIDATE_LIMIT_PERCENT = 20
SAMPLE_SIZE = 40
MIN_DEAD = 36  # of SAMPLE_SIZE
SMALL_SAMPLE_PERCENT = 90  # fewer candidates than SAMPLE_SIZE: all sampled, rounded up
VALIDITY = timedelta(days=7)
MAX_TRIES = 2  # an unverifiable link gets one retry, in a later run

NONE, OPEN, PASSED, FAILED, EXPIRED = "none", "open", "passed", "failed", "expired"
LEFT = "no_candidate_any_more"  # link status: judged, not dead, and never asked again
LISTING_REUSED = "listing_reused"  # a triggered store drops only from a sitemap read in the same run


def triggers(held: int, listed: int, previous: int | None, candidates: int) -> list[str]:
    """Which of the three triggers hold (strict comparisons, in integers)."""
    out = []
    if listed * 100 < held * LISTED_FLOOR_PERCENT:
        out.append("listed_below_held")
    if previous is not None and _fell(listed, previous):
        out.append("listed_below_previous")
    if candidates * 100 > held * CANDIDATE_LIMIT_PERCENT:
        out.append("many_candidates")
    return out


def _fell(listed: int, previous: int) -> bool:
    return listed * 100 < previous * LISTED_FLOOR_PERCENT


def next_previous(previous: int | None, listed: int, *, executed: bool) -> int:
    """The count the next run compares with. A fall does not move it until the store's drops were
    executed (or the store recovered); otherwise the fallen count would be compared with itself."""
    if previous is not None and _fell(listed, previous) and not executed:
        return previous
    return listed


def dead_needed(candidates: int) -> int:
    """How many links of the sample must be dead, for the number of candidates when it was drawn."""
    if candidates >= SAMPLE_SIZE:
        return MIN_DEAD
    return -(-candidates * SMALL_SAMPLE_PERCENT // 100)


def expired(sample: dict[str, Any], now: datetime) -> bool:
    """True when the oldest link of the sample was asked more than seven days ago."""
    asked = [datetime.fromisoformat(x["at"]) for x in sample["links"] if x["at"]]
    return bool(asked) and now - min(asked) > VALIDITY


def is_open(link: dict[str, Any]) -> bool:
    """True when the link may still be asked: never answered, or unverifiable with a retry left."""
    if not link["status"]:
        return True
    if link["status"] == LEFT:
        return False
    judged = dead_links.outcome(link["status"]) != dead_links.UNVERIFIABLE
    return not judged and link["tries"] < MAX_TRIES


def verdict(sample: dict[str, Any] | None, candidates: set[str], now: datetime) -> str:
    """What the sample says. ``candidates``: the drop candidates of THIS run; a sampled row that is
    none of them any more (listed again, renamed, sold out) counts as not dead."""
    if not sample or not sample["links"]:
        return NONE
    if expired(sample, now):
        return EXPIRED
    dead = undecided = 0
    for link in sample["links"]:
        if link["article_id"] not in candidates:
            continue
        if is_open(link):
            undecided += 1
        elif dead_links.outcome(link["status"]) == dead_links.DEAD:
            dead += 1
    need = dead_needed(len(sample["candidates"]))
    if dead + undecided < need:
        return FAILED
    return OPEN if undecided else PASSED


def carry_sample(
    sample: dict[str, Any] | None, candidates: set[str], held: Collection[str], now: datetime
) -> dict[str, Any] | None:
    """The sample a run with a complete sitemap continues with. A sampled row that is no candidate in this run is
    marked for good: it counts as not dead even when it leaves the sitemap again, so a finished result stands.
    None: there is none, it expired, or it passed and a published build has dropped its rows."""
    if not sample or expired(sample, now):
        return None
    dead = [x for x in sample["links"] if dead_links.outcome(x["status"]) == dead_links.DEAD]
    if len(dead) >= dead_needed(len(sample["candidates"])) and not any(
        x["article_id"] in held for x in dead
    ):
        return None
    links = [
        x
        if x["article_id"] in candidates or x["status"] == LEFT
        else {**x, "status": LEFT, "tries": max(x["tries"], 1), "at": x["at"] or now.isoformat()}
        for x in sample["links"]
    ]
    return {**sample, "links": links}


# --- the evidence file, kept between runs as an artifact ----------------------------------------------

EVIDENCE_VERSION = 1


def _count(value: object) -> bool:
    return type(value) is int and value >= 0


def _valid(entry: object) -> bool:
    if not isinstance(entry, dict) or set(entry) != {"previous_listed", "sample"}:
        return False
    if entry["previous_listed"] is not None and not _count(entry["previous_listed"]):
        return False
    sample = entry["sample"]
    if sample is None:
        return True
    try:
        ids, links = sample["candidates"], sample["links"]
        for x in links:
            if x["at"] and datetime.fromisoformat(x["at"]).tzinfo is None:
                return False
            if not isinstance(x["status"], str) or bool(x["status"]) != bool(x["at"]):
                return False
            if not _count(x["tries"]) or bool(x["tries"]) != bool(x["at"]):
                return False
        drawn = [x["article_id"] for x in links]
        whole = len(drawn) == len(set(drawn)) == min(SAMPLE_SIZE, len(set(ids)))
        return whole and set(drawn) <= set(ids) and len(ids) == len(set(ids))
    except (KeyError, TypeError, ValueError):
        return False


def write_evidence(stores: dict[str, dict[str, Any]], path: Path) -> None:
    """Write the evidence of every store."""
    body = {"version": EVIDENCE_VERSION, "stores": stores}
    path.write_text(json.dumps(body, sort_keys=True), encoding="utf-8")


def read_evidence(path: Path) -> dict[str, dict[str, Any]]:
    """The evidence an earlier run wrote. ``ValueError`` for anything else: evidence decides what is
    deleted, so a damaged file stops the run and is never read in part."""
    body = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(body, dict) or body.get("version") != EVIDENCE_VERSION:
        raise ValueError("not an evidence file of this version")
    stores = body.get("stores")
    if not isinstance(stores, dict):
        raise ValueError("no stores in the evidence file")
    bad = sorted(s for s, e in stores.items() if not _valid(e))
    if bad:
        raise ValueError(f"malformed evidence for {bad}")
    return stores


def with_counts(
    evidence: dict[str, dict[str, Any]], store_meta: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """``evidence`` with the listed counts saved in the base state, which win: only a published build
    moves them, while an evidence file may be older than the last published build."""
    out = dict(evidence)
    for slug, meta in store_meta.items():
        if _count(meta.get("previous_listed")):
            sample = (evidence.get(slug) or {}).get("sample")
            out[slug] = {"previous_listed": meta["previous_listed"], "sample": sample}
    return out
