"""The word "suit": a salwar suit or a tailored suit, in a message and in the catalogue.

Stores type suits in a dozen ways ("suits", "jodhpuri_suit", "tuxedo", "business plain suit", "Fashion"), so no single
product type finds them. "suit", "ethnic_suit" and "western_suit" are therefore asked of the title, type and gender
of a row instead of being compared with its product type.
"""

from __future__ import annotations

import re

SUIT_TYPES = frozenset({"suit", "ethnic_suit", "western_suit"})

# "that suits me", "will suit", "suits a tall man" are the verb.
_NOUN_RE = re.compile(
    r"(?<!\bwill\s)(?<!\bwould\s)(?<!\bto\s)(?<!\bcan\s)(?<!\bthat\s)(?<!\bwhich\s)(?<!\bnot\s)(?<!\bthis\s)(?<!\bit\s)"
    r"(?<![\w-])(?:pant\s?)?suits?\b(?!\s(?:me|my|a|an|the|your|his|her|him|them|every|any|all|(?:nahi+n?\s|nhi\s)?ka?r(?:eg[ai]|enge|t[aie]|e|\ssak\w+))\b)",
    re.IGNORECASE,
)
# "White suits dark skin", "which colour suits ...", "does black suit fair skin": the verb again.
_VERB_RE = re.compile(
    r"\bsuits?\s(?:(?!(?:for|in|with|to|that|which|on|and|\w+ing)\b)\w+\s){0,2}(?:skin|complexion|tone|body|figure|face|height)\b"
    r"|\b(?:which|what)\s(?:(?:colou?r|shade)\ssuits|(?:colou?rs|shades)\ssuit)\b"
    r"(?!\s(?:for|under|in|with|on|should|shall|do|does|did|is|are|can|could|will|would|to|go|goes|you|i|we)\b)",
    re.IGNORECASE,
)
# Not a suit to wear out, or a set another garment type already covers.
_OTHER_SUIT_RE = re.compile(
    r"\b(?:night|track|jump|swim|play|body|sweat|cat|wet|bath|boiler|sleep|skirt|anarkali|sharara|palazzo)[\s-]?suits?\b",
    re.IGNORECASE,
)
_ETHNIC_RE = re.compile(
    r"\b(?:salwars?|shalwar|patiala|punjabi|kameez|churidar|phulkari|unstitched|dupattas?|pathani|puja|pooja|straight|"
    r"a-line|kurtas?|kurtis?|anarkali|sharara|gharara|palazzos?)\b",
    re.IGNORECASE,
)
_WOMENS_RE = re.compile(r"\b(?:salwar|shalwar|patiala|punjabi|phulkari)\s(?:kameez\s)?suits?\b", re.IGNORECASE)
_WESTERN_RE = re.compile(
    r"\b(?:(?:two|three|2|3)[\s-]?(?:piece|pc|pcs)|business|office|corporate|interview|tuxedos?|tux|blazer|pant\s?suits?|italian)\b",
    re.IGNORECASE,
)


def suit_in_message(text: str) -> tuple[int, str, str | None] | None:
    """(position, kind, gender the kind implies) of the suit a message asks for."""
    if _VERB_RE.search(text):
        return None
    m = next(
        (m for m in _NOUN_RE.finditer(text) if not _OTHER_SUIT_RE.search(text[max(0, m.start() - 9) : m.end()])),
        None,
    )
    if m is None:
        return None
    start = max(text.rfind(c, 0, m.start()) for c in ",.;?!") + 1  # only the suit's own part of the message
    part = re.split(r"[,.;?!]", text[start:], maxsplit=1)[0]
    if _ETHNIC_RE.search(part):
        return m.start(), "ethnic_suit", "women" if _WOMENS_RE.search(part) else None
    return m.start(), "western_suit" if _WESTERN_RE.search(part) else "suit", None


def is_suit_row(kind: str, title: object, product_type: object, gender: object) -> bool:
    """Does this catalogue row answer a request for `kind` (one of SUIT_TYPES)?"""
    words = f"{title or ''} | {str(product_type or '').replace('_', ' ')}"
    if _OTHER_SUIT_RE.search(words) or re.search(r"\b(?:dog|pet|cat)s?\b", words, re.IGNORECASE) or not re.search(r"\b(?:suits?|tuxedos?)\b", words, re.IGNORECASE):
        return False
    if kind == "suit":
        return True
    ethnic = bool(_ETHNIC_RE.search(words)) or (str(gender).lower() == "women" and not _WESTERN_RE.search(words))
    return ethnic == (kind == "ethnic_suit")
