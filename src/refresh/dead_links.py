"""One definition of a dead product link, for every sampler and gate.

docs/ops/first-gated-rollout.md, section 5.4 point 4. ``product_path_kind`` is the function of the
n=200 gate (PR #184), moved here so that both use the same one.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import unquote

DEAD, LIVE, UNVERIFIABLE = "dead", "live", "unverifiable"
GONE = frozenset({"404", "410"})
REDIRECT_NON_PRODUCT = "redirect_to_non_product"  # status prefix; the page kind follows a colon
_LOCALE_RE = re.compile(r"[A-Za-z]{2}(-[A-Za-z]{2})?")  # `/xx` or `/xx-yy`, first segment only


def product_path_kind(path: str) -> str:
    """Classify a URL path: ``product`` | ``homepage`` | ``collection`` | ``search`` | ``other``.

    After an optional locale prefix a product page is ``/products/<handle>`` or
    ``/collections/<collection>/products/<handle>`` with a non-empty handle. Query string and fragment
    are cut first, then the path is percent-decoded once; one trailing slash is ignored; the words
    match case-insensitively as WHOLE segments; an empty segment inside the path (``//``) or extra
    segments after the handle make it ``other``.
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


def outcome(status: str) -> str:
    """``dead``, ``live`` or ``unverifiable`` for a link status. Live is a final 200 on a product
    page; whatever is neither that nor dead could not be judged."""
    if status in GONE or status.startswith(f"{REDIRECT_NON_PRODUCT}:"):
        return DEAD
    return LIVE if status == "200" else UNVERIFIABLE


IN_STOCK, SOLD_OUT, STOCK_UNKNOWN = "in_stock", "sold_out", "unknown"
_AVAILABILITY = re.compile(r"schema\.org\\?/(\w+)")
_FOR_SALE = frozenset(
    {"InStock", "InStoreOnly", "LimitedAvailability", "OnlineOnly", "PreOrder", "PreSale", "BackOrder"}
)


def page_stock(body: str) -> str:
    """What a product page says about its stock in its structured data (schema.org ``availability``). In stock when
    any variant is for sale. Reported only: a sold-out page is a live page, never a dead link."""
    said = set(_AVAILABILITY.findall(body))
    if said & _FOR_SALE:
        return IN_STOCK
    return SOLD_OUT if said & {"OutOfStock", "SoldOut"} else STOCK_UNKNOWN


def dead_rates(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    """Share of dead links among the judged ones (dead or live), two ways: ``raw``, and ``weighted`` by
    each store's share of the sampled population (``population``: the store's rows that could have
    been drawn). A sample with a limit per store over-represents small stores; the weights undo it.
    A store without a judged link has no rate and is left out. None: nothing was judged."""
    judged: dict[str, list[bool]] = {}
    population: dict[str, int] = {}
    for r in rows:
        said = outcome(r["status"])
        if said != UNVERIFIABLE:
            judged.setdefault(r["store"], []).append(said == DEAD)
            population[r["store"]] = int(r.get("population", 1))
    if not judged:
        return {"raw": None, "weighted": None}
    every = [d for ds in judged.values() for d in ds]
    total = sum(population.values())
    weighted = sum(population[s] / total * sum(ds) / len(ds) for s, ds in judged.items())
    return {"raw": round(sum(every) / len(every), 4), "weighted": round(weighted, 4)}
