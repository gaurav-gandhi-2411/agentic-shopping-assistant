"""Text for products whose store gives no description (docs/ops/first-gated-rollout.md, section 5.4).

A held product keeps the description it had. A new one gets a text from its title, product type and tags, without
the tags that only serve sales or logistics. With nothing but a title it is taken only when the title names a type.
"""

from __future__ import annotations

import html
import re
from collections.abc import Iterable
from typing import Any

from src.catalogue.hygiene import derive_category

SOURCE = "description_source"  # row field, set only when the description is not the store's own text of today
HELD, BUILT = "held", "built"
MAX_LABELS = 12

# Stores use tags to steer discounts, shipping, taxes, size charts and search pages. None of that describes the
# product, and a stale "sale" would be a false claim. Words are matched after "_" and "-" became spaces.
_NOT_ABOUT_THE_PRODUCT = re.compile(
    r"\w*sales?\b|\bbfs\b|\beoss\b|\bclearance\b|\bdiscounts?\b|\bdeals?\b|\bprices?\b|\boffers?\b|\boff$|"
    r"\bpay day\b|\bblack friday\b|\blowest\b|\bfast movers\b|\bbuy\b|\bfree\b|"
    r"\b(?:pp)?cod\b|\w*gst(?:in)?\b|\bhsn\b|\w*returns?\b|\bexchange\b|\brefund\b|\bshipping\b|\bdelivery\b|"
    r"\b(?:made?|make) to order\b|\bcustom made\b|\bready to ship\b|\bin ?stock\b|\bfew left\b|\blot\b|\barticle\b|"
    r"\bnew arrivals?\b|\bbest ?sellers?\b|\btrending\b|\bseason\b|\w*online\w*|\w*shopping\b|\bshop(?: ?all)?\b|"
    r"\bactive\b|\bupdate\b|\bexclude\b|\w*hide\b|\bcheckout\b|\bfilter\b|\boptions?\b|\bbadges\b|\w*chart\b|"
    r"^product\b|^all$|[%₹\d]",
    re.IGNORECASE,
)
_A_WORD = re.compile(r"[^\W\d_]{3}")


def plain(text: str | None) -> str:
    """``text`` without HTML, on one line."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text or ""))).strip()


def _letters(text: str) -> str:
    return re.sub(r"[\W_]", "", text).casefold()


def useful_labels(labels: Iterable[str], vendor: str = "") -> list[str]:
    """The labels that say something about the product, in order, each once, at most ``MAX_LABELS``."""
    out: dict[str, str] = {}
    shop = _letters(vendor)
    for label in labels:
        for part in re.split(r"[|;,]", plain(label)):
            words = re.sub(r"[\s_#-]+", " ", part).strip()
            if not _A_WORD.search(words) or _NOT_ABOUT_THE_PRODUCT.search(words):
                continue
            if shop and shop in _letters(words):
                continue
            out.setdefault(words.casefold(), words)
    return list(out.values())[:MAX_LABELS]


def build_text(product: dict[str, Any]) -> str | None:
    """A text from title, type and tags. None when there is only a title and it names no product type."""
    title = plain(str(product.get("title") or ""))
    vendor = str(product.get("vendor") or "")
    tags = product.get("tags") or []
    kind = useful_labels([str(product.get("product_type") or "")], vendor)
    labels = useful_labels(tags.split(",") if isinstance(tags, str) else map(str, tags), vendor)
    if not kind and not labels and derive_category("", title).category == "unknown":
        return None
    return " ".join(f"{part}." for part in (title, ", ".join(kind), ", ".join(labels)) if part)


def with_description(
    product: dict[str, Any], held: dict[str, Any] | None
) -> tuple[dict[str, Any] | None, str]:
    """The product to build a row from, and where its description comes from ("" = the store).

    ``held``: the row now in the index, None for a new product. A product of None is left out; that never happens
    to a held product that has a description.
    """
    if plain(product.get("body_html")):
        return product, ""
    kept = str((held or {}).get("detail_desc") or "")
    text, source = (kept, HELD) if kept and (held or {}).get(SOURCE) != BUILT else (build_text(product), BUILT)
    if text is None:
        text = kept or None
    if text is None:
        return None, BUILT
    return {**product, "body_html": html.escape(text, quote=False)}, source
