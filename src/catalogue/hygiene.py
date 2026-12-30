"""Build-time catalogue hygiene (Wave 1b V3(b2)(b)): category, non-fashion drop, quarantine.

Deterministic, rule-based, no LLM and no network. Used by ``scripts/build_unified_index.py``
(per-brand, after Phase A cleaning) and by ``src/retrieval/hybrid_search.py`` (to decide whether
a query's product type is itself an accessory/jewellery/footwear request).

Three outputs per row, all derived from ``product_type_name`` and the title (``prod_name``):

``category``
    One of ``garment`` / ``accessory`` / ``jewellery`` / ``footwear`` / ``non_fashion`` /
    ``unknown``. ``unknown`` means no rule fired (it is never excluded by the retrieval guard,
    so a rule gap fails open rather than hiding items).
``garment_type``
    A finer canonical type (``kurta``, ``lehenga``, ``earrings``, ``bag``, ...) or None.
``quarantine_reason``
    Non-empty when the title and the merchant product type disagree on whether the item is a
    garment at all (title "Lehenga", type "Bangles"). Which of the two is right is not decidable
    without a human, so the row is excluded from the index instead of guessed at.

Why the title head noun: titles carry modifiers and accessories ("Maroon Kundan Choker for
Lehenga", "Kurta with Palazzo and Dupatta"). The head noun is the LAST lexicon word before the
first preposition/conjunction, which resolves both of those correctly and also resolves
"Lehenga Box" to a box (non-garment).

Catalogue columns used: ``product_type_name``, ``prod_name``. The catalogue and the raw Shopify
CSVs carry no ``tags`` column, so tags cannot be used; ``detail_desc`` is deliberately not used
(descriptions mention coordinating garments and jewellery constantly, which would add noise).
"""

from __future__ import annotations

import functools
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.catalogue.hygiene_lexicon import GENERIC_TYPES, LEXICON
from src.config.store_registry import allowed_categories_by_store

CATEGORIES: tuple[str, ...] = (
    "garment",
    "accessory",
    "jewellery",
    "footwear",
    "non_fashion",
    "unknown",
)

# Categories a garment query must not return unless it asks for them (retrieval guard).
GARMENT_QUERY_EXCLUDED_CATEGORIES: frozenset[str] = frozenset(
    {"accessory", "jewellery", "non_fashion"}
)


@dataclass(frozen=True)
class CategoryResult:
    """Outcome of :func:`derive_category` for one item."""

    category: str
    garment_type: str | None
    source: str  # "type" | "title" | "none"
    quarantine_reason: str = ""


_NF = "non_fashion"
_J = "jewellery"
_F = "footwear"
_A = "accessory"
_G = "garment"


def _norm(text: object) -> str:
    """Lower-case, collapse every non-alphanumeric run to one space."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


_COMPILED: tuple[tuple[str, str, re.Pattern[str]], ...] = tuple(
    (gtype, cat, re.compile(rf"\b(?:{pat})\b")) for gtype, cat, pat in LEXICON
)


# Cut the title where the head noun phrase ends: "<head> for/with/and/& <extras>".
_HEAD_CUT = re.compile(r"\b(?:for|with|to|and|in|by|from|matching|featuring|paired|combo|pack)\b")


_TAIL_OK_WORDS: frozenset[str] = frozenset(
    # "case": "Jewelry Organizer Case" is an organiser, the case names its kind.
    {"size", "lid", "set", "sets", "combo", "pack", "pair", "ml", "gm", "gms", "pcs", "of", "case"}
)

# Colour / size / material words that may trail a container noun without making it a modifier:
# "Lehenga Box Velvet Maroon", "Gift Box - Large". Only used for the box / gift_box lexicon
# groups: for other non-fashion nouns the same words are colour modifiers ("Bottle Green",
# "Cushion Cover Red"). Deliberately excludes style words (fit, pleated, print, shaped, clutch).
_BOX_DESCRIPTOR_WORDS: frozenset[str] = frozenset(
    {
        # sizes
        "small", "medium", "large", "big", "mini", "jumbo", "xl", "xxl", "regular", "standard",
        # colours
        "red", "maroon", "pink", "orange", "yellow", "green", "blue", "navy", "white", "black",
        "grey", "gray", "beige", "cream", "brown", "gold", "golden", "silver", "purple", "violet",
        "lilac", "peach", "mustard", "rust", "wine", "burgundy", "teal", "turquoise", "ivory",
        "multicolor", "multicolour", "multi", "color", "colour", "rose",
        # materials
        "velvet", "brocade", "silk", "satin", "leather", "wooden", "wood", "mdf", "acrylic",
        "canvas", "jute", "metal",
    }
)  # fmt: skip
_BOX_DESCRIPTOR_GROUPS: frozenset[str] = frozenset({"box", "gift_box"})


def _is_tail_ok(tail: str, gtype: str = "") -> bool:
    """True when only SKU-like words follow a non-fashion noun (size, count, 1-2 char codes).

    A non-fashion noun is the head only if it ends the phrase: "Bangle Box T 69" yes,
    "Box Lakshmi Necklace" no. For the box / gift_box groups colour, size and material
    descriptors may also follow ("Lehenga Box Velvet Maroon").
    """
    descriptors = _BOX_DESCRIPTOR_WORDS if gtype in _BOX_DESCRIPTOR_GROUPS else frozenset()
    return all(
        len(w) <= 2 or w.isdigit() or w in _TAIL_OK_WORDS or w in descriptors for w in tail.split()
    )


def _last_match(text: str, skip: frozenset[str] = frozenset()) -> tuple[str, str, int] | None:
    """Last lexicon hit in *text* as (garment_type, category, end position), or None.

    Last wins (head noun of an English noun phrase). Among hits that END at the same position
    (overlapping alternatives such as "sets" inside "kurta sets"), the longest match wins.
    Lexicon groups named in *skip* are ignored.
    """
    best: tuple[int, int, str, str] | None = None  # (end, length, gtype, category)
    for gtype, cat, rx in _COMPILED:
        if gtype in skip:
            continue
        for m in rx.finditer(text):
            if cat == _NF and gtype != "gift_card" and not _is_tail_ok(text[m.end() :], gtype):
                continue  # "Box Lakshmi necklace", "Bottle Green kundan": a modifier, not the head
                # (gift cards are exempt: "Rakhi E-Gift Card - The Perfect Digital Gift" has a tagline)
            cand = (m.end(), m.end() - m.start(), gtype, cat)
            if best is None or cand[:2] > best[:2]:
                best = cand
    if best is None:
        return None
    return best[2], best[3], best[0]


def classify_type(product_type: object) -> tuple[str, str] | None:
    """(garment_type, category) from the merchant product type alone, None when generic/no hit."""
    t = _norm(product_type)
    if t in GENERIC_TYPES:
        return None
    hit = _last_match(t)
    return (hit[0], hit[1]) if hit else None


def title_head(title: object) -> tuple[str, str] | None:
    """(garment_type, category) of the title's head noun, None when no lexicon word is found."""
    t = _norm(title)
    if not t:
        return None
    cut = _HEAD_CUT.search(t)
    prefix = t[: cut.start()].strip() if cut and cut.start() > 0 else t
    hit = _last_match(prefix)
    if hit is None and prefix != t:
        hit = _last_match(t)
    if cut is not None and cut.start() > 0 and cut.group() == "and":
        # "Shirt And Kurta Organiser": in a coordinated title a trailing non-fashion noun is the
        # head. Not for gift boxes: "Kurta and Pyjama Gift Box" is still a garment bundle.
        full = _last_match(t)
        if full is not None and full[1] == _NF and full[0] != "gift_box":
            hit = full
    if hit is not None and hit[0] in ("gift_box", "hamper"):
        # "Kurta Rakhi Gift Box": a garment sold inside a gift box is still the garment.
        alt = _last_match(prefix, skip=frozenset({"gift_box", "hamper", "box", "rakhi"}))
        if alt is not None and alt[1] == _G:
            hit = alt
    if hit is not None and hit[0] == "dupatta" and re.search(r"\bsets?\b", prefix):
        # "Kurta Dupatta Set": the dupatta is a part of a garment set, not the product itself.
        alt = _last_match(prefix, skip=frozenset({"dupatta"}))
        if alt is not None and alt[1] == _G:
            hit = alt
    return (hit[0], hit[1]) if hit else None


# "Clutch In D Shape Frame", "Jutti with Frame Detailing": what follows only describes the item. "and" is not
# here: "Kemp Stone And Lakshmi Idol Studded Mathapatti" goes on to its head noun.
_DESCRIBES_FROM = re.compile(r"\b(?:for|with|in|by|from|featuring)\b")


def only_describes_fashion(
    word: re.Pattern[str], title: object, kinds: tuple[str, ...] = (_G, _J, _F, _A)
) -> bool:
    """True when *word* occurs in *title* only as a modifier of a fashion item.

    The head noun ends the phrase before the first preposition. A fashion noun after *word* in that
    phrase ("Half Frame Clutch"), or in it when *word* comes later ("Jutti with Silver Frame
    Detailing"), is what is sold. "Lakshmi Idol With Pearl Necklace" is an idol, and a "Necklace For Ganesha
    Idol" is made for one. ``kinds``: the categories of fashion item that *word* can describe.
    """
    t = _norm(title)
    cut = _DESCRIBES_FROM.search(t, 1)
    phrase = t[: cut.start()] if cut else t
    # Whom or what it is for: up to the next preposition ("For Women With Half Frame" is for women).
    if cut and cut.group() == "for" and word.search(_DESCRIBES_FROM.split(t[cut.end() :])[0]):
        return False
    hits = list(word.finditer(phrase))
    noun = _last_match(phrase[hits[-1].end() :] if hits else phrase, skip=frozenset({"hamper"}))
    return noun is not None and noun[1] in kinds


_PACKAGING_ONLY = re.compile(r"\b(?:organi[sz]ers?|trunks?|trousseau|storage|empty)\b")


def _is_gift_box_title(head_type: str, title: object) -> bool:
    """True when a non-fashion head is a gift box / plain box (not an organiser, trunk, ...)."""
    if head_type == "gift_box":
        return True
    return head_type == "box" and _PACKAGING_ONLY.search(_norm(title)) is None


# ---------------------------------------------------------------------------
# Dupatta-typed full suits ("Kurta Trousers Dupatta", "Anarkali Kurta & Dupatta")
# ---------------------------------------------------------------------------
# The feed normaliser types a listing "dupatta" whenever the title ends in the word, so ~3.6k full
# suits (libas 3,450, vastramay, jompers, tjori, kisah, ...) fill the dupatta/accessory slot.
# ``derive_category`` already re-types "<Garment> Set With Dupatta" (head noun is a garment); the
# shapes below end in the word "dupatta" itself, so the head noun is the dupatta and the title's
# EARLIER garment words must decide. Qualifiers cut the text first: "Banarasi Dupatta for Sherwani"
# and "Kota Dupatta matched with Kurta" name what the dupatta goes WITH, not what is sold.
_DUPATTA_QUALIFIER = re.compile(
    r"\b(?:for|matching|matched|featuring|paired|to (?:match|go|pair))\b"
)
_SET_OF_N = re.compile(r"^set of \d+\b")
# (pattern, garment_type for hygiene, product_type_name used by the catalogue); first match wins.
_DUPATTA_SET_WORDS: tuple[tuple[re.Pattern[str], str, str], ...] = tuple(
    (re.compile(rf"\b(?:{pat})\b"), gtype, ptype)
    for pat, gtype, ptype in (
        (r"lehengas?|ghagras?|lehnga|choli", "lehenga", "lehenga"),
        (r"sherwanis?|jodhpuri|bandhgala|achkan", "sherwani", "sherwani"),
        (r"anarkalis?", "suit_set", "anarkali"),
        (r"shararas?|ghararas?|ghararas?|gararas?", "suit_set", "sharara"),
        (r"kurtas?|kurtis?", "kurta", "kurta"),
        (r"indo ?western|indowestern", "suit_set", "indowestern"),
        (
            r"suits?|salwar|patiala|palazzos?|trousers?|pants?|pyjamas?|pajamas?|churidar|dhoti"
            r"|culotte|slip",
            "suit_set",
            "suits",
        ),
        (r"gowns?|dress|dresses", "dress", "dress"),
        (r"skirts?|tops?|blouse", "suit_set", "coord"),
    )
)


def dupatta_set_type(title: object) -> tuple[str, str] | None:
    """``(garment_type, catalogue product_type_name)`` when a dupatta-typed title is a full suit.

    None for a standalone dupatta. Considers only the text BEFORE the title's dupatta word and
    before any qualifier ("for", "matching", "matched", "to match", ...); a title opening "Set of N"
    is a bundle, so every garment word in it counts.
    """
    t = _norm(title)
    if "dupatta" not in t:
        return None
    if _SET_OF_N.match(t):
        pre = t
    else:
        q = _DUPATTA_QUALIFIER.search(t)
        region = t[: q.start()] if q else t
        idx = region.rfind("dupatta")
        if idx < 0:
            return None
        pre = region[:idx]
    for rx, gtype, ptype in _DUPATTA_SET_WORDS:
        if rx.search(pre):
            return gtype, ptype
    return None


# Catalogue product_type_name for a derive_category head type (the "<Garment> Set With Dupatta" path).
_HEAD_TO_CATALOGUE_TYPE: dict[str, str] = {"suit_set": "suits", "trousers": "suits"}


def retype_dupatta(product_type: object, title: object) -> str | None:
    """Corrected catalogue ``product_type_name`` for a dupatta-typed full suit, else None.

    The single rule behind HYGIENE_RETYPE at index load. Only rows typed "dupatta" qualify. Either
    the title is a garment set (``dupatta_set_type``), or ``derive_category`` finds a garment head
    noun ("Straight Suit Set With Dupatta"); a standalone dupatta returns None.
    """
    if _norm(product_type) != "dupatta":
        return None
    hit = dupatta_set_type(title)
    if hit is not None:
        return hit[1]
    res = derive_category(product_type, title)
    if res.category == _G and res.garment_type:
        return _HEAD_TO_CATALOGUE_TYPE.get(res.garment_type, res.garment_type)
    return None


RETYPE_ENV = "HYGIENE_RETYPE"


def retype_enabled() -> bool:
    """Kill switch for the index-load dupatta re-type: ``HYGIENE_RETYPE=0`` turns it off."""
    return os.environ.get(RETYPE_ENV, "1").strip().lower() not in {"0", "false", "off", "no"}


def derive_category(product_type: object, title: object) -> CategoryResult:
    """Derive ``category``, a finer ``garment_type`` and a quarantine reason for one item.

    Precedence:
      1. The title's head noun is non-fashion (box, trunk, hamper, gift card, ...): non_fashion,
         whatever the product type says ("Lehenga Box" typed lehenga). Exception: a box/basket
         head on a row the merchant types as a bag is an accessory (see the branch below).
      2. A specific product type decides category and garment_type (the merchant's own taxonomy).
         If the title head disagrees on garment-vs-not-garment the item is quarantined.
      3. A generic/unknown product type: the title head decides.
      4. Otherwise ``unknown``.
    """
    head = title_head(title)
    typ = classify_type(product_type)

    if head is not None and head[1] == _NF:
        if re.search(r"\bhampers?\b", _norm(product_type)) and _is_gift_box_title(head[0], title):
            # A merchant-typed hamper sold as "<occasion> Gift Box" is the hamper itself, which
            # stays searchable (voylla 'Gift Hamper' rows); only packaging-only rows (gift cards,
            # empty boxes/trunks/organisers, perfume, and 'GIFTABLES'-typed empty jewellery boxes)
            # are dropped. Keyed on the word "hamper" in the type, not on the lexicon group, because
            # 'giftables' shares that group yet is typed on empty daivik jewellery boxes.
            return CategoryResult(_A, "hamper", "type")
        if (
            typ is not None
            and typ[0] == "bag"
            and head[0] in ("box", "decor")
            and _PACKAGING_ONLY.search(_norm(title)) is None
        ):
            # A listing the merchant types as a bag is a bag even when the title ends in a
            # box/basket noun ("White Zardozi Clutch Box", "Half Basket with Lid - Tote").
            return CategoryResult(_A, "bag", "type")
        return CategoryResult(_NF, head[0], "title")
    if typ is not None:
        gtype, cat = typ
        if gtype == "dupatta" and (suit := dupatta_set_type(title)) is not None:
            # "Kurta Trousers Dupatta", "Anarkali Kurta & Dupatta": a full suit whose title ends
            # in the word dupatta (the head noun above is then the dupatta itself).
            return CategoryResult(_G, suit[0], "title")
        if head is not None and head[1] in (_G, _J, _F, _A) and cat in (_G, _J, _F, _A):
            if gtype == "dupatta" and head[1] == _G:
                # The feed normaliser typed "<Garment> Set With Dupatta" listings as dupatta
                # (libas: ~3.5k "Suit Set With Dupatta"); the bundle is the garment, so the
                # title is decisive here and nothing is quarantined.
                return CategoryResult(_G, head[0], "title")
            # A dupatta/accessory named last in a garment set title is not a contradiction.
            # "Malachite Tops", typed earrings: tops are also a kind of ear stud. Only when "top" is
            # the title's one garment word ("Black Formal Shirt" typed earrings stays held back).
            other = title_head(re.sub(r"\btops?\b", " ", _norm(title)))
            ear_tops = gtype == "earrings" and (other is None or other[1] != _G)
            if (
                (head[1] == _G) != (cat == _G)
                and not (cat == _G and head[1] == _A)
                and not ear_tops
            ):
                reason = f"title head '{head[0]}' ({head[1]}) vs product type '{gtype}' ({cat})"
                return CategoryResult(cat, gtype, "type", reason)
        return CategoryResult(cat, gtype, "type")
    if head is not None:
        return CategoryResult(head[1], head[0], "title")
    return CategoryResult("unknown", None, "none")


NON_FASHION_FILTER_ENV = "NON_FASHION_FILTER"


def non_fashion_filter_enabled() -> bool:
    """Kill switch for the query-time non-fashion filter: ``NON_FASHION_FILTER=0`` turns it off."""
    return os.environ.get(NON_FASHION_FILTER_ENV, "1").strip().lower() not in {
        "0",
        "false",
        "off",
        "no",
    }


# A row can only be non-fashion if some non-fashion lexicon pattern occurs in its title or its
# product type, so this union is an exact (not heuristic) pre-check; it skips the full derivation
# for the ~99.8% of rows with no such word (derive_category costs ~160 us/row: ~18 s over 112k).
_NF_ANY = re.compile(
    r"\b(?:" + "|".join(f"(?:{pat})" for _, cat, pat in LEXICON if cat == _NF) + r")\b"
)


@functools.lru_cache(maxsize=131072)
def _is_non_fashion_cached(product_type: str, title: str) -> bool:
    if _NF_ANY.search(_norm(title)) is None and _NF_ANY.search(_norm(product_type)) is None:
        return False
    return derive_category(product_type, title).category == _NF


def _txt(value: object) -> str:
    """Null-safe string (None / NaN -> '')."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value)


def is_non_fashion_item(product_type: object, title: object) -> bool:
    """True when the item is a non-garment (box, trunk, organiser, gift card, decor, beauty).

    The single query-time entry point for the build-time hygiene classifier (#130): the same
    :func:`derive_category` that drops these rows when an index is built, applied to retrieval
    candidates so an index built before #130 cannot surface them. A merchant-typed hamper is an
    accessory there, not non-fashion, so it stays searchable.
    """
    return _is_non_fashion_cached(_txt(product_type), _txt(title))


def non_fashion_mask(df: pd.DataFrame) -> np.ndarray:
    """Boolean array aligned with *df*: True where the row is non-fashion.

    Uses the ``category`` column when the index already carries it (rebuilt index), otherwise
    derives it from ``product_type_name`` and ``prod_name`` once per distinct pair.
    """
    if "category" in df.columns:
        return (df["category"] == _NF).to_numpy(dtype=bool)
    if "prod_name" not in df.columns:
        return np.zeros(len(df), dtype=bool)
    pts = (
        df["product_type_name"]
        if "product_type_name" in df.columns
        else pd.Series("", index=df.index)
    )
    return np.fromiter(
        (is_non_fashion_item(p, n) for p, n in zip(pts, df["prod_name"], strict=True)),
        dtype=bool,
        count=len(df),
    )


def is_garment_type_name(product_type_name: object) -> bool:
    """True when a catalogue/intent type name (``kurta``, ``lehenga``) is a garment type.

    Used by the retrieval guard: only a query whose type resolves to a garment is shielded from
    accessories/jewellery/non-fashion. Unknown names are NOT garments, so the guard stays off.
    """
    hit = classify_type(product_type_name)
    return hit is not None and hit[1] == _G


def apply_hygiene(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Add ``category``/``garment_type`` and drop non-fashion + quarantined rows.

    Returns ``(kept, report)`` where ``report`` holds two frames with the columns
    ``article_id, store, prod_name, product_type_name, price_inr, category, reason``:
    ``dropped`` (non-fashion rows) and ``quarantined`` (title-vs-type contradictions).
    Row order of ``kept`` follows the input; ``reset_index`` is applied.
    """
    pts = (
        df["product_type_name"]
        if "product_type_name" in df.columns
        else pd.Series("", index=df.index)
    )
    names = df["prod_name"] if "prod_name" in df.columns else pd.Series("", index=df.index)
    results = [derive_category(p, n) for p, n in zip(pts, names, strict=True)]
    out = df.copy()
    out["category"] = [r.category for r in results]
    out["garment_type"] = [r.garment_type for r in results]
    reasons = pd.Series([r.quarantine_reason for r in results], index=out.index)

    is_drop = out["category"] == _NF
    is_quar = (reasons != "") & ~is_drop

    cols = [
        c
        for c in ("article_id", "store", "prod_name", "product_type_name", "price_inr", "category")
        if c in out.columns
    ]
    dropped = out.loc[is_drop, cols].assign(reason="non_fashion")
    quarantined = out.loc[is_quar, cols].assign(reason=reasons[is_quar])
    kept = out.loc[~is_drop & ~is_quar].reset_index(drop=True)
    return kept, {"dropped": dropped, "quarantined": quarantined}


def _report_cols(df: pd.DataFrame) -> list[str]:
    return [
        c
        for c in ("article_id", "store", "prod_name", "product_type_name", "price_inr", "category")
        if c in df.columns
    ]


def restrict_to_allowed_categories(
    df: pd.DataFrame, allowed: Mapping[str, frozenset[str]] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop rows whose store restricts ``allowed_categories`` and whose ``category`` is outside it.

    ``allowed`` maps store slug -> allowed categories; default is the store registry's
    ``allowed_categories`` (``None`` there = unrestricted, so an empty map is a no-op). Run it
    AFTER :func:`apply_hygiene` (it needs the ``category`` column). ``unknown`` rows are kept (a
    rule gap fails open, as in the rest of this module). Returns ``(kept, dropped)`` where
    ``dropped`` has the hygiene report columns plus ``reason``.
    """
    rules = allowed_categories_by_store() if allowed is None else allowed
    cols = _report_cols(df)
    if not rules or "store" not in df.columns or "category" not in df.columns:
        return df, df.iloc[0:0][cols].assign(reason="")
    stores = df["store"].fillna("").astype(str).str.lower()
    drop = pd.Series(False, index=df.index)
    for slug, cats in rules.items():
        drop |= (stores == slug.lower()) & ~df["category"].isin(set(cats) | {"unknown"})
    dropped = df.loc[drop, cols].assign(reason="category_not_allowed_for_store")
    return df.loc[~drop].reset_index(drop=True), dropped
