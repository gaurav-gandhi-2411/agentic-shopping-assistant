"""Query-time fashion ALLOWLIST (docs/fashion-allowlist.md): an item is shown only if it classifies
into a fashion class; unknown means excluded.

Replaces the keyword DENYLIST (``hygiene.is_non_fashion_item``) at query time. The denylist failed
open: every non-fashion noun nobody had listed yet (box, trunk, tray, phone case, ...) was served,
and each incident added one more word. Here the evidence order is

  1. merchant ``product_type`` against ``fashion_allowlist.yaml`` (fashion class, excluded, or
     generic/unknown),
  2. tags (rows that carry them; the unified catalogue has none today),
  3. the title head noun (the keyword lexicon in ``hygiene_lexicon.py``, fashion categories only),
  4. nothing found: EXCLUDED.

A merchant type that maps to a fashion class can still be overruled by the title head noun (the
VETO: "Lehenga Box Velvet Maroon" is typed ``lehenga`` but is a box; a bag-typed "Clutch Box" is
still a bag). Hampers are excluded (architect decision 2026-12-01).

``NON_FASHION_FILTER=0`` (``hygiene.non_fashion_filter_enabled``) disables the allowlist at its call
sites (HybridRetriever mask and ``search_postprocess.select_results``), as it did the keyword filter.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.catalogue.hygiene import _PACKAGING_ONLY, _norm, _txt, classify_type, title_head
from src.catalogue.hygiene_lexicon import LEXICON

ALLOWLIST_PATH = Path(__file__).with_name("fashion_allowlist.yaml")
FASHION_CLASSES: tuple[str, ...] = ("garment", "footwear", "jewellery", "accessory")
_NF = "non_fashion"


@dataclass(frozen=True)
class FashionVerdict:
    """Outcome of :func:`classify_fashion`.

    ``source`` is the evidence that decided: ``type`` | ``tags`` | ``title`` (eligible or excluded
    by that step), ``veto`` (a fashion-typed row whose title head noun is non-fashion) or ``none``
    (no step could place the row: fail closed). ``type_status`` is how the product_type itself
    resolved: ``mapped`` (in fashion_types), ``excluded``, ``generic`` or ``unknown``.
    """

    eligible: bool
    fashion_class: str | None
    source: str
    type_status: str
    reason: str = ""


@dataclass(frozen=True)
class Allowlist:
    """Parsed ``fashion_allowlist.yaml`` (every key normalised with ``hygiene._norm``)."""

    version: int
    type_class: dict[str, str]
    generic: frozenset[str]
    excluded: dict[str, str]
    title_categories: frozenset[str]
    title_excluded_groups: frozenset[str]
    tag_excluded: frozenset[str]
    tag_class: dict[str, str]
    extra_nouns: tuple[tuple[str, re.Pattern[str]], ...]
    # (store, normalised generic product_type) -> fashion class; see the YAML for the rule.
    store_defaults: dict[tuple[str, str], str]
    # store -> extra nouns that only count for that store (ishhaara sells jewellery: "X Set").
    store_nouns: dict[str, tuple[tuple[str, re.Pattern[str]], ...]]
    title_veto: re.Pattern[str] | None
    # Non-garment nouns that block the STORE DEFAULT only (too generic to veto every row).
    store_default_block: re.Pattern[str] | None = None
    # store -> ((pattern A, pattern B), ...): a title matching BOTH A and B is a gift bundle
    # (Amendment 5), excluded whatever its merchant type says.
    bundle_vetoes: dict[str, tuple[tuple[re.Pattern[str], re.Pattern[str]], ...]] = field(
        default_factory=dict
    )


def _build(raw: dict[str, Any]) -> Allowlist:
    type_class: dict[str, str] = {}
    for cls, names in raw["fashion_types"].items():
        if cls not in FASHION_CLASSES:
            raise ValueError(f"fashion_allowlist.yaml: unknown fashion class {cls!r}")
        for name in names:
            key = _norm(name)
            if key in type_class and type_class[key] != cls:
                raise ValueError(f"fashion_allowlist.yaml: {name!r} in {type_class[key]} and {cls}")
            type_class[key] = cls
    generic = frozenset(_norm(n) for n in raw["generic_types"])
    excluded = {_norm(k): str(v) for k, v in raw["excluded_types"].items()}
    clash = (set(type_class) & generic) | (set(type_class) & set(excluded)) | (generic & set(excluded))
    if clash:
        raise ValueError(f"fashion_allowlist.yaml: type listed twice: {sorted(clash)}")
    rules = raw["tag_rules"]
    tag_class: dict[str, str] = {}
    for cls in FASHION_CLASSES:
        for tag in rules.get(cls, []):
            tag_class.setdefault(_norm(tag), cls)
    fallback = raw["title_fallback"]
    extra: list[tuple[str, re.Pattern[str]]] = []
    for cls, words in (fallback.get("extra_nouns") or {}).items():
        if cls not in FASHION_CLASSES:
            raise ValueError(f"fashion_allowlist.yaml: unknown extra_nouns class {cls!r}")
        alt = "|".join(re.escape(_norm(w)) for w in words)
        extra.append((cls, re.compile(rf"\b(?:{alt})\b")))
    veto_words = [_norm(w) for w in (fallback.get("title_veto_words") or [])]
    veto_rx = (
        re.compile(r"\b(?:" + "|".join(re.escape(w) for w in veto_words) + r")\b")
        if veto_words
        else None
    )
    block_words = [_norm(w) for w in (fallback.get("store_default_block_words") or [])]
    block_rx = (
        re.compile(r"\b(?:" + "|".join(re.escape(w) for w in block_words) + r")\b")
        if block_words
        else None
    )
    store_nouns: dict[str, tuple[tuple[str, re.Pattern[str]], ...]] = {}
    for store, by_cls in (fallback.get("store_extra_nouns") or {}).items():
        pats: list[tuple[str, re.Pattern[str]]] = []
        for cls, words in by_cls.items():
            if cls not in FASHION_CLASSES:
                raise ValueError(f"fashion_allowlist.yaml: unknown store_extra_nouns class {cls!r}")
            alt = "|".join(re.escape(_norm(w)) for w in words)
            pats.append((cls, re.compile(rf"\b(?:{alt})\b")))
        store_nouns[str(store).strip().lower()] = tuple(pats)
    store_defaults: dict[tuple[str, str], str] = {}
    for store, by_type in (raw.get("store_type_defaults") or {}).items():
        for ptype, cls in by_type.items():
            if cls not in FASHION_CLASSES:
                raise ValueError(f"fashion_allowlist.yaml: unknown store default class {cls!r}")
            if _norm(ptype) not in generic:
                raise ValueError(
                    f"fashion_allowlist.yaml: store default for non-generic type {ptype!r}"
                )
            store_defaults[(str(store).strip().lower(), _norm(ptype))] = cls
    bundle_vetoes: dict[str, tuple[tuple[re.Pattern[str], re.Pattern[str]], ...]] = {}
    for store, rules_ in (raw.get("bundle_vetoes") or {}).items():
        pairs: list[tuple[re.Pattern[str], re.Pattern[str]]] = []
        for rule in rules_:
            a = "|".join(re.escape(_norm(w)) for w in rule["with"])
            b = "|".join(re.escape(_norm(w)) for w in rule["and_any"])
            pairs.append((re.compile(rf"\b(?:{a})\b"), re.compile(rf"\b(?:{b})\b")))
        bundle_vetoes[str(store).strip().lower()] = tuple(pairs)
    return Allowlist(
        bundle_vetoes=bundle_vetoes,
        store_defaults=store_defaults,
        store_nouns=store_nouns,
        title_veto=veto_rx,
        store_default_block=block_rx,
        version=int(raw["version"]),
        type_class=type_class,
        generic=generic,
        excluded=excluded,
        title_categories=frozenset(fallback["fashion_categories"]),
        title_excluded_groups=frozenset(fallback["excluded_groups"]),
        tag_excluded=frozenset(_norm(t) for t in rules.get("excluded", [])),
        tag_class=tag_class,
        extra_nouns=tuple(extra),
    )


@functools.lru_cache(maxsize=1)
def load_allowlist() -> Allowlist:
    """Parse the versioned YAML once per process."""
    with ALLOWLIST_PATH.open(encoding="utf-8") as fh:
        return _build(yaml.safe_load(fh))


# Exact pre-checks (a row can only be vetoed / placed by the title if some lexicon word occurs in
# it), so the full head-noun derivation runs only for the few rows that need it.
_VETO_ANY = re.compile(
    r"\b(?:"
    + "|".join(f"(?:{pat})" for gtype, cat, pat in LEXICON if cat == _NF or gtype == "hamper")
    + r")\b"
)
_LEXICON_ANY = re.compile(r"\b(?:" + "|".join(f"(?:{pat})" for _, _, pat in LEXICON) + r")\b")


def _tag_tokens(tags: object) -> tuple[str, ...]:
    """Normalised tag tokens from a comma-joined string or any iterable of strings."""
    if tags is None or (isinstance(tags, float) and pd.isna(tags)):
        return ()
    items: Iterable[object] = tags.split(",") if isinstance(tags, str) else tags  # type: ignore[assignment]
    try:
        out = [_norm(t) for t in items]
    except TypeError:
        return ()
    return tuple(sorted({t for t in out if t}))


@functools.lru_cache(maxsize=8192)
def _norm_type(product_type: str) -> str:
    """``hygiene._norm`` memoised: there are only a few hundred distinct product types."""
    return _norm(product_type)


def _title_veto(product_type: str, title: str, norm_title: str) -> str:
    """Non-empty reason when the title head noun says the row is not clothing, jewellery, ...

    Non-fashion head nouns (box, trunk, organiser, gift card, decor, beauty) and hamper heads veto.
    A row the merchant types as a bag keeps a box/basket head ("Clutch Box", "Half Basket with Lid
    - Tote") unless the title says packaging-only.
    """
    if _VETO_ANY.search(norm_title) is None:
        return ""
    head = title_head(title)
    if head is None:
        return ""
    gtype, cat = head
    if cat != _NF and gtype != "hamper":
        return ""
    typ = classify_type(product_type)
    if typ is not None and typ[0] == "bag" and gtype in ("box", "decor"):
        if _PACKAGING_ONLY.search(norm_title) is None:
            return ""
    return f"title head noun '{gtype}'"


def _extra_noun_class(al: Allowlist, norm_title: str, store: str = "") -> str | None:
    """Class of the LAST extra noun in the title (head noun of an English noun phrase), or None.

    Global extra nouns plus the ones declared for *store* only."""
    best: tuple[int, str] | None = None
    for cls, rx in al.extra_nouns + al.store_nouns.get(store, ()):
        for m in rx.finditer(norm_title):
            if best is None or m.end() > best[0]:
                best = (m.end(), cls)
    return best[1] if best else None


def _from_tags(al: Allowlist, tags: tuple[str, ...]) -> str | None:
    """'excluded', a fashion class, or None. An excluded tag wins over any fashion tag."""
    if not tags:
        return None
    if any(t in al.tag_excluded for t in tags):
        return "excluded"
    for t in tags:
        if t in al.tag_class:
            return al.tag_class[t]
    return None


def _classify(
    product_type: str, title: str, tags: tuple[str, ...], store: str = ""
) -> FashionVerdict:
    al = load_allowlist()
    key = _norm_type(product_type)
    norm_title = _norm(title)
    if key in al.excluded:
        return FashionVerdict(False, None, "type", "excluded", al.excluded[key])
    for pat_a, pat_b in al.bundle_vetoes.get(store, ()):
        if pat_a.search(norm_title) and (m := pat_b.search(norm_title)) is not None:
            return FashionVerdict(
                False, None, "veto", "bundle", f"gift bundle: '{m.group(0)}' sold with the item"
            )
    cls = al.type_class.get(key)
    if cls is not None:
        veto = _title_veto(product_type, title, norm_title)
        if veto:
            return FashionVerdict(False, None, "veto", "mapped", veto)
        return FashionVerdict(True, cls, "type", "mapped")

    status = "generic" if key in al.generic else "unknown"
    tag_hit = _from_tags(al, tags)
    if tag_hit == "excluded":
        return FashionVerdict(False, None, "tags", status, "excluded tag")
    if tag_hit is not None:
        veto = _title_veto(product_type, title, norm_title)
        if veto:
            return FashionVerdict(False, None, "veto", status, veto)
        return FashionVerdict(True, tag_hit, "tags", status)

    # Non-fashion words (phone case, katar, rakhi gift, magnet, ...). Amendment 4: they run BEFORE the
    # lexicon head noun, so a lexicon hit ("achkan buttons set", "saree gift box") cannot beat one,
    # and they veto every positive that follows (lexicon, extra nouns, store words, store default).
    if al.title_veto is not None and (m := al.title_veto.search(norm_title)) is not None:
        return FashionVerdict(False, None, "title", status, f"title veto word '{m.group(0)}'")
    head = title_head(title) if _LEXICON_ANY.search(norm_title) is not None else None
    if head is not None:
        gtype, cat = head
        if cat in al.title_categories and gtype not in al.title_excluded_groups:
            return FashionVerdict(True, cat, "title", status)
        return FashionVerdict(False, None, "title", status, f"title head noun '{gtype}'")
    extra = _extra_noun_class(al, norm_title, store)
    if extra is not None:
        return FashionVerdict(True, extra, "title", status, "extra noun")
    # Store context, the last resort and only for a GENERIC type: a single-category store (a
    # footwear brand whose shoes are titled by model name only) types everything "Fashion". Fail
    # closed (Amendment 4): the default never admits a title carrying a non-garment noun the
    # lexicon does not know (bottle, mat, tea, kitchen, towel, thali, ...).
    store_cls = al.store_defaults.get((store, key)) if status == "generic" else None
    if store_cls is not None:
        if al.store_default_block is not None and (
            m := al.store_default_block.search(norm_title)
        ) is not None:
            return FashionVerdict(
                False, None, "none", status, f"store default blocked by non-garment word '{m.group(0)}'"
            )
        return FashionVerdict(True, store_cls, "store", status, f"store default for {store}")
    return FashionVerdict(False, None, "none", status, "no product_type, tag or title noun placed it")


# Small cache for the per-query path (select_results sees a few hundred candidates per search,
# many repeated across searches). The catalogue scan below does NOT use it: it dedupes locally and
# retains nothing, which keeps ~10 MB of strings out of the resident set.
_classify_cached = functools.lru_cache(maxsize=16384)(_classify)


def _store_key(store: object) -> str:
    return _txt(store).strip().lower()


def classify_fashion(
    product_type: object, title: object, tags: object = None, store: object = None
) -> FashionVerdict:
    """The single query-time fashion decision (see module docstring for the evidence order)."""
    return _classify_cached(_txt(product_type), _txt(title), _tag_tokens(tags), _store_key(store))


def is_fashion_item(
    product_type: object, title: object, tags: object = None, store: object = None
) -> bool:
    """True when the item is eligible to be shown (classifies into a fashion class)."""
    return classify_fashion(product_type, title, tags, store).eligible


def fashion_verdicts(df: pd.DataFrame) -> list[FashionVerdict]:
    """One verdict per row of *df* (``product_type_name`` or ``product_type``, ``prod_name``, ``tags``)."""
    n = len(df)
    pt_col = "product_type_name" if "product_type_name" in df.columns else "product_type"
    # tolist(): iterating an Arrow-backed pandas column element by element is ~2x slower
    pts: list[object] = df[pt_col].tolist() if pt_col in df.columns else [""] * n
    titles: list[object] = df["prod_name"].tolist() if "prod_name" in df.columns else [""] * n
    tags: list[object] = df["tags"].tolist() if "tags" in df.columns else [None] * n
    stores: list[object] = df["store"].tolist() if "store" in df.columns else [None] * n
    seen: dict[tuple[str, str, tuple[str, ...], str], FashionVerdict] = {}
    out: list[FashionVerdict] = []
    for p, t, g, s in zip(pts, titles, tags, stores, strict=True):
        k = (_txt(p), _txt(t), _tag_tokens(g), _store_key(s))
        v = seen.get(k)
        if v is None:
            v = seen[k] = _classify(*k)
        out.append(v)
    return out


def fashion_mask(df: pd.DataFrame) -> np.ndarray:
    """Boolean array aligned with *df*: True where the row is ELIGIBLE (classifies as fashion)."""
    return np.fromiter(
        (v.eligible for v in fashion_verdicts(df)), dtype=bool, count=len(df)
    )
