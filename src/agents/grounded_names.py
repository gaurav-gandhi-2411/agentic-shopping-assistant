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


# garment / product-type nouns: a capped name keeps the first one so it never loses "what it is"
_GARMENTS = frozenset(
    "kurta kurti kurtas kurtis anarkali lehenga saree sari dress dresses shirt shirts tshirt tee "
    "top tops blouse trousers pants jeans shorts skirt jacket coat blazer sweater hoodie cardigan "
    "sherwani dupatta stole scarf jutti juttis mojari sandals sneakers shoes heels flats loafers "
    "boots bag clutch handbag watch belt gown jumpsuit palazzo salwar churidar leggings joggers "
    "socks".split()
)
_TYPE_SUFFIX = frozenset("set suit choli pants".split())  # "Kurta Set", "Saree ... " pairs
# a head that says nothing about WHAT the item is: "Pack of 3", "2 Pack", "Size M"
_GENERIC_HEAD = re.compile(
    r"(?i)^(?:(?:pack|set|combo|pair|lot|bundle)\s+of\s+\d+|\d+\s*-?\s*(?:pack|pcs|pieces|pairs?)|"
    r"size\s+\w+|free\s+size)$"
)


def _cap(name: str, product_type: str = "") -> str:
    """At most MAX_NAME_CHARS on a word boundary, always keeping a product-type noun."""
    if len(name) <= MAX_NAME_CHARS:
        return name
    words = name.split()
    idx = next((i for i, w in enumerate(words) if w.lower().strip(",.()") in _GARMENTS), None)
    if idx is not None:
        end = idx + 1 if idx + 1 < len(words) and words[idx + 1].lower() in _TYPE_SUFFIX else idx
        kind = " ".join(words[idx : end + 1])
        taken: list[str] = []
        for w in words[:idx]:
            if len(" ".join([*taken, w, kind])) > MAX_NAME_CHARS:
                break
            taken.append(w)
        return " ".join([*taken, kind])
    cut = name[:MAX_NAME_CHARS]
    cut = cut[: cut.rfind(" ")] if " " in cut else cut
    parts = cut.split()
    while len(parts) > 1 and parts[-1].lower().strip(",") in _DANGLING_END:
        parts.pop()
    out = " ".join(parts).rstrip(" ,-:")
    if product_type and product_type.lower() not in out.lower():
        room = MAX_NAME_CHARS - len(product_type) - 1
        out = (
            f"{out[:room].rsplit(' ', 1)[0]} {product_type}"
            if len(out) > room
            else f"{out} {product_type}"
        )
    return out


def _product_type(item: dict[str, Any]) -> str:
    pt = str(item.get("product_type") or "").replace("_", " ").strip()
    return pt if pt and pt.lower() != "nan" and "," not in pt and len(pt.split()) <= 3 else ""


def name_parts(item: dict[str, Any]) -> tuple[str, str]:
    """(short display name, the colour tag that was stripped or "")."""
    raw = re.sub(r"\s+", " ", str(item.get("display_name") or item.get("prod_name") or "")).strip()
    if not raw:
        return "", ""
    tag = ""
    segs = [s.strip() for s in raw.split(_STORE_SEP)]
    head = segs[0]
    if len(segs) == 1 or len(re.findall(r"[A-Za-z]", head)) < 2:
        base = raw  # no store suffix, or a head too short to be a name
    elif _GENERIC_HEAD.match(head) and len(segs) >= 3:
        base = f"{head} {segs[1]}"  # "Pack of 3 | Cotton Socks | Zudio": the 2nd segment says what
    else:
        base = head
    # the colour tag may sit before or after the store suffix: look at the original tail first
    m = _TRAIL_PAREN.search(raw)
    if m and _is_colour_tag(m.group(1), base):
        tag = m.group(1).strip()
    m2 = _TRAIL_PAREN.search(base)
    if m2 and _is_colour_tag(m2.group(1), base[: m2.start()]):
        tag = tag or m2.group(1).strip()
        base = base[: m2.start()].strip()
    pt = _product_type(item)
    out = _cap(base, pt) or raw
    if _GENERIC_HEAD.match(out) and pt:
        out = f"{out} {pt}"  # "Pack of 3 | Zudio" alone would read "Pack of 3"
    return out, tag


def short_name(item: dict[str, Any]) -> str:
    """The name to show in a sentence (see module docstring)."""
    return name_parts(item)[0]


_WORD = re.compile(r"[A-Za-z0-9]+")
_BLANK = re.compile(r"[\s\-‐-―]*")  # whitespace and hyphens/dashes between name words
_HYPHEN = re.compile(r"[\-‐-―]")
_MIN_FUZZY_WORDS = (
    2  # one shared word is ordinary prose; two in a row before a token is a retyped name
)
_FUNCTION_WORDS = frozenset("the a an and or of with in for to at on by from is are as".split())


def _stem(word: str) -> str:
    w = word.lower()
    return w[:-1] if len(w) > 3 and w.endswith("s") else w


def _typed_copy_word(word: str, known: set[str]) -> bool:
    return word.lower() not in _FUNCTION_WORDS and _stem(word) in known


def _norm_pattern(words: list[str]) -> str:
    return r"\W+".join(re.escape(w) for w in words)


def strip_tail_repeat(text: str, name: str, tag: str = "") -> str:
    """Remove a typed copy of ``name`` (or its first >= 2 words) that ends ``text``.

    "the plain Black Cotton Plain Kurta " + token for that item would print the name twice.
    One-word names count too, with up to two typed colour-tag words in front and a typed
    "(tag)" after: "Wine Dress " / "Dress (Wine) " before the token of an item named "Dress".
    """
    words = name.split()
    if words:
        tagw = tag.split()
        # up to two typed words in front belong to the model's own label for the item: its colour
        # tag, a colour word, or a Title-Case word ("Pink Silk Saree" for a catalogue "Silk
        # Saree"); the label is replaced by the catalogue name, so an invented colour never
        # survives as the item's label
        label = "|".join([*map(re.escape, tagw), *sorted(_COLOURS)])
        stop = (
            "the|a|an|this|that|our|your|these|those|try|get|go|pick|see|like|love|choose|grab|"
            "take|consider|and|or|with|for|at|of|to|in|also|then|plus|both|here|next|more|other|"
            "another|first|second|third|each|every|any|some|all|just|only|maybe|perhaps"
        )
        lead = rf"(?:(?:{label}|(?-i:(?!(?i:{stop})\b)[A-Z][a-z]+))\W+){{0,2}}"
        paren = rf"(?:\s*\(\s*{_norm_pattern(tagw)}\s*\))?" if tagw else ""
        m = re.search(rf"(?i)\b{lead}{_norm_pattern(words)}{paren}\W*$", text)
        if m:
            return text[: m.start()]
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


# "<name> – the " / "<name>: " / "<name>, the " right before a token: a comma or colon, or a SPACED
# dash (an unspaced one is a hyphen inside a word), then an optional article
_CONNECTOR_TAIL = re.compile(r"(?i)(?:\s*[,:]|\s+[\-‐-―−])\s*(?:(?:the|a|an|this|that)\s+)?$")


def strip_connector_echo(text: str, name: str, others: list[dict[str, Any]]) -> str | None:
    """Drop "– the" / ": " / ", the" after a typed full ``name`` that ends ``text`` before a token.

    "...the Blue Kurta – the " + token of that same item would print the name twice. The typed copy
    is kept (it reads naturally: "...the Blue Kurta at Rs 787") and only the connector and article
    go; the caller then adds nothing but the price. Returns None (no change) unless the COMPLETE
    ``name`` sits right before the connector, with a word boundary in front of it, and no other
    shown item (``others``, excluding this one) fits the typed words better (a retyped rival name
    such as "Embroidered Kurta" for a shown "Kurta"). Never removes the only occurrence of a name.
    """
    words = name.split()
    tail = _CONNECTOR_TAIL.search(text)
    if not words or tail is None:
        return None
    head = text[: tail.start()]
    m = re.search(rf"(?i)(?<![\w\-‐-―−]){_norm_pattern(words)}$", head)
    if m is None:
        return None
    # the words in front of the name belong to it when they are a rival's name ("Embroidered")
    if rival_fits_typed_better(head, {"display_name": name}, others) or glued_rival_fragment(
        head[: m.start()], {"display_name": name}, others
    ):
        return None
    return head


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
    if len(words) == 1:
        patterns.append(_norm_pattern(words))  # "[item:9] kurta" for an item named "Kurta"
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


_CLAUSE_BREAK = re.compile(r"[,;:.!?()–—]")
_MIN_PHRASE_MATCH = 2  # one shared word ("kurta") is prose, not a description of this item
_MIN_PHRASE_PRECISION = 0.6  # share of the typed content words that the item's title backs
_PHRASE_WINDOW = 10


def _title_words(item: dict[str, Any]) -> set[str]:
    raw = str(item.get("display_name") or item.get("prod_name") or "")
    return {_stem(w) for w in _WORD.findall(raw.lower())}


_INNER_DASH = re.compile(r"(?<=\w)[–—―−](?=\w)")
# a hyphen-like char hugging the end of a word: what a partial name strip leaves behind ("off-")
_DANGLING_DASH = re.compile(r"\w[-‐-―−]\s*$")
_COLOUR_WORDS = frozenset(_stem(w) for w in _COLOURS | _COLOUR_MODS)


def glued_rival_fragment(leftover: str, item: dict[str, Any], others: list[dict[str, Any]]) -> bool:
    """True when what a name strip left before the token would glue a rival's name fragment on.

    ``leftover`` is the typed text with a copy of the item's own name removed. Two shapes fail
    closed: a word with a dash still attached ("off-" + "White Sherwani"), and a last word that
    belongs to another shown item's title, not to this one's, and is not a plain colour word
    ("embroidered" + "Sherwani" for a rival "Embroidered Sherwani"; "Blue" before "Cotton Kurta"
    stays a colour label that the catalogue name replaces).
    """
    if _DANGLING_DASH.search(leftover):
        return True
    words = _typed_words(leftover)
    if not words:
        return False
    last, own = words[-1], _title_words(item)
    return (
        last not in own
        and last not in _COLOUR_WORDS
        and any(last in _title_words(o) for o in others)
    )


def _typed_words(before: str) -> list[str]:
    """Stemmed content words of the clause that ends right before a token."""
    # a dash with no space around it ("off–white", "off—white") is a hyphen inside a word; only a
    # spaced dash ("Kurta – just") separates clauses
    before = _INNER_DASH.sub("-", before)
    tail = _CLAUSE_BREAK.split(before.rstrip(" ,"))[-1]
    return [
        _stem(w)
        for w in _WORD.findall(tail.lower())
        if w not in _FUNCTION_WORDS and w not in _PHRASE_FILLER
    ][-_PHRASE_WINDOW:]


def rival_fits_typed_better(
    before: str, item: dict[str, Any], others: list[dict[str, Any]]
) -> bool:
    """True when the typed words before ``item``'s token fit ANOTHER shown item strictly better.

    "the off-white sherwani [item:A]" with A "White Sherwani" and B "Off-White Sherwani": the
    typed words are B's name; stripping the part that is A's would leave "off-" glued to A's name
    and price. The caller fails closed (like a name mismatch) instead of printing that.
    """
    own = _title_words(item)
    words = _typed_words(before)
    for k in range(_MIN_PHRASE_MATCH, len(words) + 1):
        win = words[-k:]
        mine = sum(w in own for w in win)
        for o in others:
            theirs = _title_words(o)
            got = sum(w in theirs for w in win)
            # the typed words must be the rival's WHOLE short name: "Blue Cotton Kurta" typed for
            # "Cotton Kurta" is a colour label on a nested name, not the name of "... Kurta Set"
            whole = {_stem(w) for w in _WORD.findall(short_name(o).lower())} <= set(win)
            if win[-1] in theirs and got >= _MIN_PHRASE_MATCH and got > mine and whole:
                return True
    return False


def typed_phrase_names_item(
    before: str, item: dict[str, Any], others: list[dict[str, Any]]
) -> bool:
    """True when the clause just before an ``[item:ID]`` token already names that item.

    The model sometimes writes "the Off-White Sherwani from Azania [item:A]": its own descriptive
    name, then the token. Printing the catalogue title after it names the item twice. A suffix of
    the clause (back to the last comma / dash / bracket) counts as naming the item when it ends
    on a word of the item's title, shares >= 2 words with it and >= 60% of its content words are
    in the title ("navy blue suit blazer" for "Men's Navy Blue Solid ... Blazer"), AND no other
    shown item shares as many. ``others`` must exclude this item. An item with the same short name
    as another (twins) is never treated as named: the twin matches equally, so the strict
    "no other item shares as many" test already rejects it (checked by mutation, 2026-12-14).
    """
    own = _title_words(item)
    if not own:
        return False
    words = _typed_words(before)
    rivals = [_title_words(o) for o in others]
    for k in range(_MIN_PHRASE_MATCH, len(words) + 1):
        win = words[-k:]
        matched = sum(w in own for w in win)
        if (
            win[-1] in own
            and matched >= _MIN_PHRASE_MATCH
            and matched / k >= _MIN_PHRASE_PRECISION
            and all(sum(w in r for w in win) < matched for r in rivals)
        ):
            return True
    return False


_PHRASE_FILLER = frozenset(
    "just only also this that these those our your try pick get both".split()
)

_REPEAT = re.compile(r"(?i)\b((?:[\w'’-]+\s+){1,7}[\w'’-]+)\s+\1\b")


_REPEAT_WORD = re.compile(r"(?i)\b([A-Za-z]{4,})\s+\1\b")
_REPEAT_OK = frozenset(
    "that they this very well many much more most even were been have than".split()
)


def _one_word(m: re.Match[str]) -> str:
    return m.group(0) if m.group(1).lower() in _REPEAT_OK else m.group(1)


def collapse_repeats(text: str) -> str:
    """Collapse an immediately repeated run: "Name Name" -> "Name", "Kurta Kurta" -> "Kurta".

    A single repeated word is collapsed only from four letters up and not for words that can
    legitimately double ("that that").
    """
    for _ in range(3):
        new = _REPEAT_WORD.sub(_one_word, _REPEAT.sub(r"\1", text))
        if new == text:
            break
        text = new
    return text
