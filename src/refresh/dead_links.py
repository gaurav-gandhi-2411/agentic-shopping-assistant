"""One definition of a dead product link, for every sampler and gate.

docs/ops/first-gated-rollout.md, section 5.4 point 4. ``product_path_kind`` is the function of the
n=200 gate (PR #184), moved here so that both use the same one.
"""

from __future__ import annotations

import json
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
_FOR_SALE = frozenset(
    {"instock", "instoreonly", "limitedavailability", "onlineonly", "preorder", "presale", "backorder"}
)
_NOT_FOR_SALE = frozenset({"outofstock", "soldout", "discontinued"})
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_JSON_LD_RE = re.compile(
    r"<script[^>]*application/ld\+json[^>]*>(.*?)</script>", re.DOTALL | re.IGNORECASE
)
_AVAILABILITY_RE = re.compile(r"schema\.org\\?/(\w+)")
_HANDLE_RE = re.compile(r"/products/([^/?#]+)")
# Two places where a Shopify product page names its own product id: the analytics object and the page object.
_PRODUCT_ID_RES = (
    re.compile(r'\bmeta\s*=\s*\{"product":\{"id":(\d+)'),
    re.compile(r'"rtyp":"product","rid":(\d+)'),
)


def page_product_id(body: str) -> str:
    """The id of the product the page is about, "" when it names none or two different ones."""
    ids = {i for pattern in _PRODUCT_ID_RES for i in pattern.findall(body)}
    return ids.pop() if len(ids) == 1 else ""


def _products(node: Any) -> list[dict[str, Any]]:
    """The products a JSON-LD block describes itself, not the ones they only refer to."""
    if isinstance(node, list):
        return [p for n in node for p in _products(n)]
    if not isinstance(node, dict):
        return []
    kinds = node.get("@type")
    if {"Product", "ProductGroup"} & {str(k) for k in (kinds if isinstance(kinds, list) else [kinds])}:
        return [node]
    return _products(node.get("@graph")) + _products(node.get("mainEntity"))


def _values(node: Any, key: str) -> list[str]:
    """``key`` of a product, of its offers and of its variants."""
    if isinstance(node, list):
        return [v for n in node for v in _values(n, key)]
    if not isinstance(node, dict):
        return []
    own = [node[key]] if isinstance(node.get(key), str) else []
    return own + _values(node.get("offers"), key) + _values(node.get("hasVariant"), key)


def _handles(text: str) -> set[str]:
    return {unquote(h).casefold() for h in _HANDLE_RE.findall(text)}


def page_stock(body: str, url: str = "") -> str:
    """What the product page ``url`` says about its stock in its structured data (schema.org ``availability``).
    In stock when any variant is for sale. Pages also describe related products: only the page's own product
    counts, and when it cannot be told apart the answer is unknown. Reported only: a sold-out page is a live
    page, never a dead link."""
    body = _COMMENT_RE.sub("", body)
    products = []
    for block in _JSON_LD_RE.findall(body):
        try:
            products += _products(json.loads(block, strict=False))
        except (ValueError, RecursionError):
            continue
    if products:
        named = [(p, _handles(" ".join(_values(p, "url") + _values(p, "@id")))) for p in products]
        own = [p for p, handles in named if handles & _handles(url)]
        nameless = [p for p, handles in named if not handles]
        own = own or (nameless if len(nameless) == 1 else [])
        said = {v.rsplit("/", 1)[-1].lower() for v in _values(own, "availability")}
        if said & _FOR_SALE:
            return IN_STOCK
        return SOLD_OUT if said & _NOT_FOR_SALE else STOCK_UNKNOWN
    # No product in JSON-LD: other markup does not say whose stock it is, so all of it has to agree.
    said = {v.lower() for v in _AVAILABILITY_RE.findall(body)}
    if said & _FOR_SALE and said & _NOT_FOR_SALE:
        return STOCK_UNKNOWN
    if said & _FOR_SALE:
        return IN_STOCK
    return SOLD_OUT if said & _NOT_FOR_SALE else STOCK_UNKNOWN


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
