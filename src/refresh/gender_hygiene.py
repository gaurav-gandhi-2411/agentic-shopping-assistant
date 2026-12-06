"""Build-time gender correction: product name's leading word vs the gender label.

Pre-registered rule: docs/ops/incremental-build-rules.md section 5. Pure functions, no I/O.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import pandas as pd

_MEN = frozenset({"men", "mens", "man", "gents", "gent", "male", "boys", "boy"})
_WOMEN = frozenset({"women", "womens", "woman", "ladies", "lady", "female", "girls", "girl"})
_LABELS = ("men", "women")

# Outcomes of ``resolve_gender``.
CORRECTED = "corrected"
NO_CONFLICT = "no_conflict"
AMBIGUOUS = "ambiguous"
HYPHENATED_REASON = "hyphenated_leading_word"

# Leading two-word phrases whose first word is a gender word but not a gender signal
# (rules doc 5a). Keep short; add only with a real product name as evidence.
_NOT_A_SIGNAL = frozenset({"man repeller", "ladies man", "boy friend", "man made", "girl friday"})


@dataclass(frozen=True)
class GenderDecision:
    """Result for one row. ``after`` equals ``before`` unless ``outcome == CORRECTED``."""

    outcome: str
    before: str
    after: str
    reason: str


def _words(text: object) -> list[str]:
    return re.findall(r"[a-z]+", str(text or "").lower())


def _gender_of_words(words: list[str]) -> set[str]:
    found: set[str] = set()
    if _MEN.intersection(words):
        found.add("men")
    if _WOMEN.intersection(words):
        found.add("women")
    return found


def _leading_token(name: object) -> str:
    """First whitespace-delimited word, lowercased, one trailing possessive removed."""
    parts = str(name or "").lower().split()
    token = parts[0] if parts else ""
    for suffix in ("'s", "’s"):
        if token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def _is_denylisted(name: object) -> bool:
    parts = str(name or "").lower().split()[:2]
    return len(parts) == 2 and " ".join(parts) in _NOT_A_SIGNAL


def leading_gender(name: object) -> str | None:
    """Gender named by the FIRST word of ``name`` ("men"/"women"), else None.

    None also for a punctuated token ("Man-Made") or a denylisted phrase ("Man Repeller").
    """
    token = _leading_token(name)
    if not token.isascii() or not token.isalpha() or _is_denylisted(name):
        return None
    found = _gender_of_words([token])
    return next(iter(found)) if found else None


def _hyphen_piece_gender(name: object) -> str | None:
    """Gender of the first piece of a punctuated leading token, else None."""
    token = _leading_token(name)
    if token.isalpha() and token.isascii():
        return None
    pieces = _words(token)
    found = _gender_of_words(pieces[:1])
    return next(iter(found)) if found else None


def resolve_gender(
    name: object, label: object, product_type: object, tags: list[str] | tuple[str, ...]
) -> GenderDecision:
    """Apply the registered rule to one row; see the rules doc for the order of the steps."""
    before = str(label or "").strip().lower()
    g = leading_gender(name)
    piece = _hyphen_piece_gender(name)
    if g is None and piece is not None and before in _LABELS and before != piece:
        return GenderDecision(AMBIGUOUS, before, before, HYPHENATED_REASON)
    if g is None or before not in _LABELS or before == g:
        return GenderDecision(NO_CONFLICT, before, before, "no_conflict")
    type_words = _words(product_type)
    tag_words = [w for t in tags for w in _words(t)]
    if "unisex" in _words(name) + type_words + tag_words:
        return GenderDecision(AMBIGUOUS, before, before, "unisex_marker")
    for source, words in (("product_type", type_words), ("tags", tag_words)):
        evidence = _gender_of_words(words)
        if len(evidence) == 2:
            return GenderDecision(AMBIGUOUS, before, before, f"{source}_both_genders")
        if evidence == {g}:
            return GenderDecision(CORRECTED, before, g, f"{source}_agrees_with_name")
        if evidence:
            return GenderDecision(AMBIGUOUS, before, before, f"{source}_supports_label")
    return GenderDecision(CORRECTED, before, g, "leading_word_no_other_evidence")


# ---------------------------------------------------------------------------
# Query-time (index-load) application of the SAME rule (HYGIENE_GENDER_FIX)
# ---------------------------------------------------------------------------
GENDER_FIX_ENV = "HYGIENE_GENDER_FIX"


def gender_fix_enabled() -> bool:
    """Kill switch for the index-load gender correction: ``HYGIENE_GENDER_FIX=0`` disables it."""
    return os.environ.get(GENDER_FIX_ENV, "1").strip().lower() not in {"0", "false", "off", "no"}


def _tag_tuple(tags: object) -> tuple[str, ...]:
    """Hashable tag tuple from None / NaN / comma string / iterable (the catalogue has none today)."""
    if tags is None or (isinstance(tags, float) and tags != tags):
        return ()
    if isinstance(tags, str):
        return tuple(t.strip() for t in tags.split(",") if t.strip())
    try:
        return tuple(str(t) for t in tags)  # type: ignore[attr-defined]
    except TypeError:
        return ()


_ALL_GENDER_WORDS = _MEN | _WOMEN
_FIRST_LETTERS = re.compile(r"[a-z]+")


def _resolve_fast(
    name: str, label: str, product_type: str, tags: tuple[str, ...]
) -> GenderDecision:
    """:func:`resolve_gender` with an exact shortcut for the ~99% of names that cannot conflict.

    ``resolve_gender`` returns NO_CONFLICT unless the leading token (or, for a punctuated token,
    its first letter run) is a gender word, so a name whose first letter run is not one is decided
    without the full path. Same output as ``resolve_gender`` (asserted in tests).
    """
    parts = name.lower().split()
    first = _FIRST_LETTERS.search(parts[0]) if parts else None
    if first is None or first.group(0) not in _ALL_GENDER_WORDS:
        before = label.strip().lower()
        return GenderDecision(NO_CONFLICT, before, before, "no_conflict")
    return resolve_gender(name, label, product_type, tags)


def resolve_gender_frame(df: pd.DataFrame) -> list[GenderDecision]:
    """One :func:`resolve_gender` decision per row of *df*, computed once per distinct
    ``(prod_name, gender, product_type_name, tags)`` tuple.

    This is the service-side entry point of the builder's rule (``incremental.py`` calls
    :func:`resolve_gender` directly per new/changed row); both run the identical function, so a
    row gets the identical decision on either path.
    """
    n = len(df)
    names = df["prod_name"].tolist() if "prod_name" in df.columns else [""] * n
    labels = df["gender"].tolist() if "gender" in df.columns else [""] * n
    ptypes = df["product_type_name"].tolist() if "product_type_name" in df.columns else [""] * n
    tags = df["tags"].tolist() if "tags" in df.columns else [None] * n
    seen: dict[tuple[str, str, str, tuple[str, ...]], GenderDecision] = {}
    out: list[GenderDecision] = []
    for nm, lb, pt, tg in zip(names, labels, ptypes, tags, strict=True):
        key = (
            "" if nm is None else str(nm),
            "" if lb is None else str(lb),
            "" if pt is None else str(pt),
            _tag_tuple(tg),
        )
        d = seen.get(key)
        if d is None:
            d = seen[key] = _resolve_fast(*key)
        out.append(d)
    return out
