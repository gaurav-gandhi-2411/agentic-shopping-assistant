"""Short display names and repetition cleanup for grounded item rendering.

The live eval of 2026-12-05 (docs/grounding-live-eval-2026-12-05.md) showed rendered replies that
were hard to read: raw catalogue titles with a store suffix and a colour tag ("Peacock Blue Solid
Slim Fit Formal Shirt | Metal (Blue shirt)") and names printed twice when the model also typed the
name or a descriptor next to ``[item:ID]``. This module is pure and deterministic.

    short_name(item)                      "Peacock Blue Solid Slim Fit Formal Shirt"
    name_parts(item)                      (short name, stripped colour tag such as "Blue shirt")
    strip_tail_repeat(text, name)         drop a typed copy of the name just before the token
    strip_head_repeat(text, name, tag)    drop a typed copy of the name / tag just after the token
    collapse_repeats(text)                "X Y X Y" -> "X Y" (two or more words repeated at once)
"""

from __future__ import annotations

import re
from typing import Any

MAX_NAME_CHARS = 60  # a card title is read in a sentence; past this a name starts to bury the line
_STORE_SEP = " | "
_TRAIL_PAREN = re.compile(r"\s*\(([^()]*)\)\s*$")
_COLOURS = frozenset(
    "black white grey gray red blue green yellow orange pink purple brown beige cream ivory navy "
    "maroon mustard teal olive turquoise gold silver khaki coral peach lavender magenta wine rust "
    "burgundy charcoal multi multicolour multicolor offwhite violet indigo lilac mint rose tan "
    "camel copper bronze".split()
)
_COLOUR_MODS = frozenset("dark light bright pastel deep pale off sea neon".split())
_DANGLING_END = frozenset("and or with in of for the a an to at on by from & -".split())


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def _is_colour_tag(content: str, name: str) -> bool:
    """True for a "(Blue shirt)" style tag: colour words plus one type word, or already in the name."""
    words = _words(content)
    if not words or len(words) > 4:
        return False
    if all(w in set(_words(name)) for w in words):
        return True  # nothing the name does not already say
    lead = words[:-1] if len(words) > 1 else words
    return all(w in _COLOURS or w in _COLOUR_MODS for w in lead) and (
        len(words) > 1 or words[0] in _COLOURS
    )


def _cap(name: str) -> str:
    if len(name) <= MAX_NAME_CHARS:
        return name
    cut = name[:MAX_NAME_CHARS]
    cut = cut[: cut.rfind(" ")] if " " in cut else cut
    parts = cut.split()
    while len(parts) > 1 and parts[-1].lower().strip(",") in _DANGLING_END:
        parts.pop()
    return " ".join(parts).rstrip(" ,-:")


def name_parts(item: dict[str, Any]) -> tuple[str, str]:
    """(short display name, the colour tag that was stripped or "")."""
    raw = re.sub(r"\s+", " ", str(item.get("display_name") or item.get("prod_name") or "")).strip()
    if not raw:
        return "", ""
    tag = ""
    head, sep, _store = raw.partition(_STORE_SEP)
    base = head.strip() if sep and len(re.findall(r"[A-Za-z]", head)) >= 2 else raw
    # the colour tag may sit before or after the store suffix: look at the original tail first
    m = _TRAIL_PAREN.search(raw)
    if m and _is_colour_tag(m.group(1), base):
        tag = m.group(1).strip()
    m2 = _TRAIL_PAREN.search(base)
    if m2 and _is_colour_tag(m2.group(1), base[: m2.start()]):
        tag = tag or m2.group(1).strip()
        base = base[: m2.start()].strip()
    return _cap(base) or raw, tag


def short_name(item: dict[str, Any]) -> str:
    """The name to show in a sentence (see module docstring)."""
    return name_parts(item)[0]


_WORD = re.compile(r"[A-Za-z0-9]+")
_BLANK = re.compile(r"[\s\-‐-―]*")  # whitespace and hyphens/dashes between name words
_HYPHEN = re.compile(r"[\-‐-―]")
_MIN_FUZZY_WORDS = 3  # a 1-2 word overlap ("kurta set") is ordinary prose, not a retyped name
_FUNCTION_WORDS = frozenset("the a an and or of with in for to at on by from is are as".split())


def _stem(word: str) -> str:
    w = word.lower()
    return w[:-1] if len(w) > 3 and w.endswith("s") else w


def _typed_copy_word(word: str, known: set[str]) -> bool:
    return word.lower() not in _FUNCTION_WORDS and _stem(word) in known


def _norm_pattern(words: list[str]) -> str:
    return r"\W+".join(re.escape(w) for w in words)


def strip_tail_repeat(text: str, name: str) -> str:
    """Remove a typed copy of ``name`` (or its first >= 2 words) that ends ``text``.

    "the plain Black Cotton Plain Kurta " + token for that item would print the name twice.
    """
    words = name.split()
    for k in range(min(len(words), 8), 1, -1):
        m = re.search(rf"(?i)\b{_norm_pattern(words[:k])}\W*$", text)
        if m:
            return text[: m.start()]
    # a retyped near-copy ("Wine Glitter Sheath Dress" before "Wine Glitter Sheath Party Dress"):
    # >= 3 words directly before the token, every one of them a word of the name
    known = {_stem(w) for w in _WORD.findall(name)}
    toks = list(_WORD.finditer(text))
    start = len(toks)
    right = len(text)  # start of the text that must be blank between a word and what follows it
    while start > 0:
        t = toks[start - 1]
        gap_after = text[t.end() : right]
        if not _BLANK.fullmatch(gap_after):
            break
        if t.group(0).lower() in _FUNCTION_WORDS:
            # only inside a hyphenated word ("Fit-and-Flare"), never a spaced "with the"
            gap_before = text[toks[start - 2].end() : t.start()] if start >= 2 else ""
            if not (_HYPHEN.search(gap_after) and _HYPHEN.search(gap_before)):
                break
        elif not _typed_copy_word(t.group(0), known):
            break
        start, right = start - 1, t.start()
    while start < len(toks) and toks[start].group(0).lower() in _FUNCTION_WORDS:
        start += 1  # a span never opens on a hyphenated "and"
    return text[: toks[start].start()] if len(toks) - start >= _MIN_FUZZY_WORDS else text


def strip_head_repeat(text: str, name: str, tag: str) -> str:
    """Remove a typed copy of the name, its colour tag or a "<colour> .. <type>" echo right after a token.

    Handles "[item:A] (Black kurta)", "[item:A] Black Cotton Plain Kurta", "[item:A] dark red
    trousers" (tag "Dark Red trousers") and "[item:A] red pleated trousers" (colour + <= 2 words +
    type).
    """
    words = name.split()
    patterns: list[str] = []
    if tag:
        patterns.append(rf"\(\s*{_norm_pattern(tag.split())}\s*\)")
    patterns += [_norm_pattern(words[:k]) for k in range(min(len(words), 8), 1, -1)]
    if tag:
        patterns.append(_norm_pattern(tag.split()))
        tw = tag.split()
        if len(tw) >= 2:
            colour = _norm_pattern(tw[:-1])
            patterns.append(rf"{colour}(?:\s+[A-Za-z-]+){{0,2}}\s+{re.escape(tw[-1])}s?")
    for pat in patterns:
        m = re.match(rf"(?i)\s*{pat}(?![A-Za-z0-9])", text)
        if m:
            rest = text[m.end() :]
            return (" " + rest) if rest[:1].isalnum() else rest
    return text


_REPEAT = re.compile(r"(?i)\b((?:[\w'’-]+\s+){1,7}[\w'’-]+)\s+\1\b")


def collapse_repeats(text: str) -> str:
    """Collapse a run of two or more words that is immediately repeated ("Name Name" -> "Name")."""
    for _ in range(3):
        new = _REPEAT.sub(r"\1", text)
        if new == text:
            break
        text = new
    return text
