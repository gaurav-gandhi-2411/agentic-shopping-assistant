"""What becomes of held rows that their store's sitemap does not list: the pure rule, no I/O.

docs/ops/first-gated-rollout.md, section 5.7. First every such row is resolved with what the store's feed said:
renamed, sold out, or verified as live but unlisted not long ago. Only the rest are drop candidates. When a trigger of
``drop_rule`` holds, a seeded sample of the candidates decides: they drop, they are kept, or (mixed) each row
gets its own answer. ``drop_rule`` still judges the samples drawn under section 5.4.

What this adds to a store's evidence entry (see ``drop_rule``), all optional::

    "feed": {"next_page": int, "started": iso, "done": iso | "",     # reading the store's feed over several runs
             "seen": {article_id: [handle, in_stock | None, iso]}}   # unlisted held rows the feed showed
    "kept": {article_id: iso}                                        # verified live but unlisted, and when
    "sample": {"rule": "5.7", "candidates": [...], "mixed": iso | "",
               "links": [{"article_id", "handle", "status", "tries", "at", "outcome", "new_handle"}, ...]}
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from src.refresh import dead_links as dead
from src.refresh import drop_rule

RULE = "5.7"
SEED = 20261231  # recorded in section 5.7
KEPT_FOR = timedelta(days=30)

REMOVABLE, KEEP, RENAME, UNVERIFIABLE = "removable", "keep", "rename", "unverifiable"  # a link's outcome
RESOLVED = "resolved_by_feed"  # sampled, then the feed showed it renamed or sold out: left out like a rename
LEFT = drop_rule.LEFT  # sampled, then listed again: counts for neither result
_LEFT_OUT = frozenset({RENAME, RESOLVED})

KEPT, MIXED, FEED_NOT_READ = "kept", "mixed", "feed_not_read"  # verdicts besides those of drop_rule

Entry = dict[str, Any]


def _fresh(at: str, now: datetime, limit: timedelta = drop_rule.VALIDITY) -> bool:
    return bool(at) and now - datetime.fromisoformat(at) <= limit


@dataclass
class Unlisted:
    """The held rows the sitemap does not list, by what is known about them."""

    renamed: dict[str, str] = field(default_factory=dict)  # article id -> its address that the sitemap lists
    sold_out: set[str] = field(default_factory=set)
    kept: set[str] = field(default_factory=set)
    candidates: set[str] = field(default_factory=set)


def is_new(sample: dict[str, Any] | None) -> bool:
    """True for a sample drawn under section 5.7."""
    return bool(sample) and sample.get("rule") == RULE  # type: ignore[union-attr]


def feed_read(entry: Entry, now: datetime) -> bool:
    """True when the store's feed was read to its end, starting not more than 7 days ago."""
    feed = entry.get("feed") or {}
    return bool(feed.get("done")) and _fresh(feed["started"], now)


def resolve(
    held: dict[str, str],
    listed: frozenset[str],
    fetched: dict[str, tuple[str, bool | None]],
    entry: Entry,
    now: datetime,
) -> Unlisted:
    """Sort the held rows (article id -> canonical handle) that are not ``listed``.

    ``fetched``: article id -> (handle, in stock or None when unknown) of this run's products; it wins over
    what earlier runs saw. A row without a handle cannot be checked and is left alone."""
    known: dict[str, tuple[str, bool | None]] = {
        a: (h, stock)
        for a, (h, stock, at) in ((entry.get("feed") or {}).get("seen") or {}).items()
        if _fresh(at, now)
    }
    if is_new(entry.get("sample")):
        for x in entry["sample"]["links"]:
            if x["outcome"] == RENAME and _fresh(x["at"], now):
                known[x["article_id"]] = (x["new_handle"], None)
    known.update(fetched)
    kept = {a for a, at in (entry.get("kept") or {}).items() if _fresh(at, now, KEPT_FOR)}
    out = Unlisted()
    for aid, old in held.items():
        if not old or old in listed:
            continue
        handle, in_stock = known.get(aid, ("", None))
        if handle in listed:
            out.renamed[aid] = handle
        elif in_stock is False:
            out.sold_out.add(aid)
        elif aid in kept:
            out.kept.add(aid)
        else:
            out.candidates.add(aid)
    return out


# --- one sampled link ------------------------------------------------------------------------------


def link_outcome(
    row: dict[str, Any], held_handle: str, final_handle: str, listed: frozenset[str], ids: dict[str, str]
) -> tuple[str, str]:
    """``(outcome, new handle)`` of a checked link. ``row``: status, stock, product_id (the id the final page
    names, "" when it names none) and article_id. ``ids``: handle -> product id as the feed showed them."""
    said = dead.outcome(row["status"])
    if said != dead.LIVE:
        return (REMOVABLE if said == dead.DEAD else UNVERIFIABLE), ""
    product = row["product_id"] or ids.get(final_handle, "")
    if final_handle != held_handle:
        if not product:
            return UNVERIFIABLE, ""
        if product != row["article_id"]:
            return REMOVABLE, ""  # the held product was replaced by another one
        if final_handle in listed:
            return RENAME, final_handle
    elif product and product != row["article_id"]:
        return UNVERIFIABLE, ""
    return {dead.SOLD_OUT: REMOVABLE, dead.IN_STOCK: KEEP}.get(row["stock"], UNVERIFIABLE), ""


# --- the sample ------------------------------------------------------------------------------------


def new_sample(candidates: set[str]) -> dict[str, Any]:
    """A sample nobody was asked about yet."""
    return {"rule": RULE, "candidates": sorted(candidates), "mixed": "", "links": []}


def in_order(ids: list[str]) -> list[str]:
    """The seeded order in which candidates are asked."""
    out = sorted(ids)
    random.Random(SEED).shuffle(out)  # noqa: S311 - a sample, not a secret
    return out


def is_open(link: dict[str, Any]) -> bool:
    """True when the link may still be asked: never answered, or unverifiable with its retry left."""
    if not link["outcome"]:
        return True
    return link["outcome"] == UNVERIFIABLE and link["tries"] < drop_rule.MAX_TRIES


def _links(sample: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {x["article_id"]: x for x in sample["links"]}


def drawn(sample: dict[str, Any], candidates: set[str]) -> list[str]:
    """The sample proper: the first 40 in the seeded order, renames replaced by the next candidate."""
    links, out = _links(sample), []
    for aid in in_order(sample["candidates"]):
        link = links.get(aid)
        if link["outcome"] in _LEFT_OUT if link else aid not in candidates:
            continue
        out.append(aid)
        if len(out) == drop_rule.SAMPLE_SIZE:
            break
    return out


def to_ask(sample: dict[str, Any], candidates: set[str]) -> list[str]:
    """The candidates to ask next, in order: the sample, or every one of them in a mixed store."""
    links = _links(sample)
    pool = in_order(sample["candidates"]) if sample["mixed"] else drawn(sample, candidates)
    return [a for a in pool if a in candidates and (a not in links or is_open(links[a]))]


def verdict(sample: dict[str, Any], candidates: set[str], now: datetime) -> str:
    """``passed`` (the candidates may drop), ``kept``, ``mixed``, ``open``, ``expired`` or ``none``."""
    if sample["mixed"]:
        return MIXED
    if drop_rule.expired(sample, now):
        return drop_rule.EXPIRED
    ids, links = drawn(sample, candidates), _links(sample)
    if not ids:
        return drop_rule.NONE
    said = [links.get(a) for a in ids]
    undecided = sum(x is None or is_open(x) for x in said)
    removable = sum(x is not None and x["outcome"] == REMOVABLE for x in said)
    keep = sum(x is not None and x["outcome"] == KEEP for x in said)
    need = drop_rule.dead_needed(len(ids))
    if max(removable, keep) + undecided < need:
        return MIXED
    if undecided:
        return drop_rule.OPEN
    if removable < need:
        return KEPT
    late = any(x["outcome"] == RENAME for x in sample["links"])
    return MIXED if late else drop_rule.PASSED  # a late rename: the others are checked row by row


def carry(sample: dict[str, Any] | None, now_unlisted: Unlisted, now: datetime) -> dict[str, Any] | None:
    """The sample a store continues with, brought up to date with this run's candidates. None: none, or
    it expired. A mixed store is never sampled again: its old answers are asked again one by one."""
    if sample is None or not sample["mixed"] and drop_rule.expired(sample, now):
        return None
    links = []
    for x in sample["links"]:
        aid = x["article_id"]
        if aid in now_unlisted.candidates:
            stale = bool(sample["mixed"]) and not _fresh(x["at"], now)
            back = x["outcome"] in (LEFT, RESOLVED) and sample["mixed"]
            if stale or back:
                x = {**x, "status": "", "tries": 0, "at": "", "outcome": "", "new_handle": ""}
        elif aid in now_unlisted.renamed or aid in now_unlisted.sold_out:
            if x["outcome"] != RENAME:
                x = {**x, "outcome": RESOLVED, "at": x["at"] or now.isoformat()}
        elif aid not in now_unlisted.kept:
            x = {**x, "outcome": LEFT, "at": x["at"] or now.isoformat()}
        links.append(x)
    ids = set(sample["candidates"])
    if sample["mixed"]:
        ids |= now_unlisted.candidates
    return {**sample, "candidates": sorted(ids), "links": links}


def settle(entry: Entry, candidates: set[str], now: datetime) -> str:
    """Write the sample's result into ``entry`` and return the verdict."""
    sample = entry["sample"]
    said = verdict(sample, candidates, now)
    if said == KEPT:
        oldest = min(x["at"] for x in sample["links"] if x["at"])
        entry["kept"] = {
            **(entry.get("kept") or {}),
            **{a: oldest for a in candidates & set(sample["candidates"])},
        }
        entry["sample"] = None
    elif said == MIXED:
        entry["sample"] = {**sample, "mixed": sample["mixed"] or now.isoformat()}
        entry["kept"] = {
            **(entry.get("kept") or {}),
            **{x["article_id"]: x["at"] for x in sample["links"] if x["outcome"] == KEEP},
        }
    return said


def may_drop(entry: Entry, unlisted: Unlisted, now: datetime) -> tuple[str, set[str]]:
    """What the evidence of a triggered store allows: the verdict, and the candidates that may drop."""
    sample = entry.get("sample")
    if not sample:
        return drop_rule.NONE, set()
    if not feed_read(entry, now):
        return FEED_NOT_READ, set()  # any candidate may still be a renamed product
    covered = unlisted.candidates & set(sample["candidates"])
    if not is_new(sample):
        said = drop_rule.verdict(sample, unlisted.candidates | unlisted.sold_out, now)
        return said, covered if said == drop_rule.PASSED else set()
    said = verdict(sample, unlisted.candidates, now)
    if said == drop_rule.PASSED:
        return said, covered
    if said != MIXED:
        return said, set()
    proven = {
        x["article_id"] for x in sample["links"] if x["outcome"] == REMOVABLE and _fresh(x["at"], now)
    }
    return said, covered & proven


# --- reading it back -------------------------------------------------------------------------------


def _when(value: object, *, empty: bool = False) -> bool:
    if value == "" and empty:
        return True
    return isinstance(value, str) and datetime.fromisoformat(value).tzinfo is not None


def _count(value: object) -> bool:
    return type(value) is int and value >= 0


def valid_sample(sample: dict[str, Any]) -> bool:
    """Whether a 5.7 sample is whole. May raise what a damaged value raises."""
    ids, links = sample["candidates"], sample["links"]
    asked = [x["article_id"] for x in links]
    return (
        set(sample) == {"rule", "candidates", "mixed", "links"}
        and _when(sample["mixed"], empty=True)
        and all(isinstance(i, str) for i in ids)
        and len(ids) == len(set(ids))
        and len(asked) == len(set(asked))
        and set(asked) <= set(ids)
        and all(
            isinstance(x["handle"], str)
            and bool(x["handle"].encode())
            and isinstance(x["status"], str)
            and _count(x["tries"])
            and bool(x["tries"]) == bool(x["at"])
            and x["outcome"] in ("", REMOVABLE, KEEP, RENAME, UNVERIFIABLE, RESOLVED, LEFT)
            and _when(x["at"], empty=True)
            and bool(x["outcome"]) == bool(x["at"])
            and isinstance(x["new_handle"], str)
            and bool(x["new_handle"]) == (x["outcome"] == RENAME)
            for x in links
        )
    )


def valid_extras(entry: Entry) -> bool:
    """Whether ``feed`` and ``kept`` are whole, when present. May raise what a damaged value raises."""
    kept, feed = entry.get("kept", {}), entry.get("feed")
    if not isinstance(kept, dict) or not all(_when(at) for at in kept.values()):
        return False
    if feed is None:
        return True
    return (
        set(feed) == {"next_page", "started", "done", "seen"}
        and _count(feed["next_page"])
        and _when(feed["started"])
        and _when(feed["done"], empty=True)
        and all(
            isinstance(h, str) and stock in (True, False, None) and _when(at)
            for h, stock, at in feed["seen"].values()
        )
    )
