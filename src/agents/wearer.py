"""Who the clothes are for, from the relatives and roles a message names (English and Hinglish).

A named person is the wearer unless the message only uses them to say whose event it is ("my brother's wedding"),
who somebody else is ("the groom's father"), who comes along ("with my husband") or who has an opinion
("my husband says"). When two people of different genders are left and neither is marked with "for", "ke liye" or
"needs", the answer is None: guessing would hide half the catalogue. Standard library only, like intent_parser.
"""

from __future__ import annotations

import re

_IN_LAW = r"(?:[\s-]in[\s-]?laws?)?"
_MEN = (
    rf"father{_IN_LAW}|dad{_IN_LAW}|daddy|papa(?:\s?ji)?|pita\s?ji|husband|pati|boyfriend|"
    rf"brother{_IN_LAW}|brothers|bhaiya|bhai(?:\s(?:ji|sahab))?|sons?{_IN_LAW}|beta|damaad|jija(?:\s?ji)?|jiju|"
    r"devar|jeth(?:\s?ji)?|sasur(?:\s?ji)?|uncle|chacha(?:\s?ji)?|mama\s?ji|mama(?=\s(?:ke\sliye|ko)\b)|"
    r"mausa(?:\s?ji)?|(?:ph|f)ufa(?:\s?ji)?|grandfather|grandpa|dada\s?ji|dada(?=\s(?:ke\sliye|ko)\b)|"
    r"nana\s?ji|nana(?=\s(?:ke\sliye|ko)\b)|nephew|bhatija|bhanja|grooms?m[ae]n|best\sman|groom|dulh[ae]"
)
_WOMEN = (
    rf"mother{_IN_LAW}|mom{_IN_LAW}|mum{_IN_LAW}|mumm?y|mumma|maa|mata\s?ji|wife|patni|biwi|girlfriend|"
    rf"sister{_IN_LAW}|sisters|didi|be?he?n|daughters?{_IN_LAW}|beti|bahu|bhabhi(?:\s?ji)?|nanad|"
    r"saas|saasu?\smaa|aunt|aunt(?:y|ie)(?:\s?ji)?|chachi(?:\s?ji)?|mami(?:\s?ji)?|mausi(?:\s?ji)?|maasi|bua(?:\s?ji)?|"
    r"grandmother|grandma|dadi(?:\s?(?:ji|maa))?|nani(?:\s?(?:ji|maa))?|niece|bhatiji|bhanji|bridesmaids?|bride|dulhan"
)
_ANYONE = r"friends?|family|cousins?|siblings?|relatives?|parents?|dost|guests?|side(?!\sprofile)"
_PERSON_RE = re.compile(rf"\b(?:(?P<men>{_MEN})|(?P<women>{_WOMEN}))\b", re.IGNORECASE)
_COUPLE = {"groom", "bride", "dulha", "dulhe", "dulhan"}

_WEDDING = r"wedding|marriage|shaa?di|engagement|sagai|reception|anniversary"
_EVENT = (
    rf"{_WEDDING}|sangeet|meh[ae]?ndi|haldi|roka|tilak|cocktail|birthday|party|function|ceremony|day|puja|pooja"
)
_OWN = r"(?:'s|’s|s'|\s(?:ki|ke|ka))"
_BETWEEN = r"(?:(?:best|big|own|upcoming|younger|elder|badi|bade|chhoti|chhote|cousin)\s)?"
_IS_WHOSE_PERSON_RE = re.compile(rf"{_OWN}\s{_BETWEEN}(?:{_MEN}|{_WOMEN}|{_ANYONE})\b", re.IGNORECASE)
_IS_WHOSE_EVENT_RE = re.compile(
    rf"(?:{_OWN}\s{_BETWEEN}(?:{_EVENT})|\s(?:{_WEDDING}))\b", re.IGNORECASE
)
_SIDE_RE = re.compile(r"\sside\b(?!\sprofile)", re.IGNORECASE)
_HAS_OPINION_RE = re.compile(
    r"\s(?:says?|said|thinks?|loves?|likes?|hates?|told|wants\sme|is\sgetting\smarried)\b", re.IGNORECASE
)
_OF_THE_RE = re.compile(r"\bof\s(?:the\s)?$", re.IGNORECASE)
_ALONG_RE = re.compile(r"\b(?:with|and|aur|&)\s(?:my|mere|meri)?\s?$", re.IGNORECASE)
_SELF_ALONG_RE = re.compile(r"\b(?:me|i|main)\s(?:and|aur|&)\s(?:my|mere|meri)?\s?$", re.IGNORECASE)

_FOR_BEFORE_RE = re.compile(r"\bfor\s(?:(?:my|the|our|a|an|his|her|cousin|dear|elder|younger|little)\s){0,3}$", re.IGNORECASE)
_FOR_AFTER_RE = re.compile(r"\s(?:ji\s)?(?:ke\sliye|ko|needs?|wants?\s(?!me\b)|ko\schahiye)\b", re.IGNORECASE)
_MY_BEFORE_RE = re.compile(r"\b(?:my|mere|meri|cousin|for|the)\s$", re.IGNORECASE)

# Also used to call somebody ("bhai, show me ..."), so they need a sign that a person is meant.
_ALSO_AN_ADDRESS = re.compile(r"bhai|bhaiya|didi|be?he?n|beta|aunt(?:y|ie)|uncle", re.IGNORECASE)


def wearer_gender(text: str) -> str | None:
    """ "men", "women", or None when no wearer is named or two of different genders are."""
    text = " ".join(text.split())
    named: set[str] = set()
    marked: set[str] = set()
    for m in _PERSON_RE.finditer(text):
        word, before, after = m.group(0).lower(), text[: m.start()], text[m.end() :]
        gender = "men" if m.group("men") else "women"
        is_marked = bool(_FOR_BEFORE_RE.search(before) or _FOR_AFTER_RE.match(after))
        if word in ("son", "father", "mother") and re.match(r"\sof\s(?!the\b)", after):
            continue
        if _IS_WHOSE_PERSON_RE.match(after) or _SIDE_RE.match(after) or _OF_THE_RE.search(before):
            continue
        if word not in _COUPLE and _IS_WHOSE_EVENT_RE.match(after):
            continue
        if _HAS_OPINION_RE.match(after) or _SELF_ALONG_RE.search(before):
            continue
        if re.search(r"\bwith\s(?:my|the|mere|meri)?\s?$", before):
            continue
        if _ALSO_AN_ADDRESS.fullmatch(word) and not (is_marked or _MY_BEFORE_RE.search(before)):
            continue
        named.add(gender)
        if is_marked or (marked and _ALONG_RE.search(before)):
            marked.add(gender)
    found = marked or named
    return next(iter(found)) if len(found) == 1 else None


_KID = (
    r"(?:kids?|child(?:ren)?|bach?ch(?:[aei]|on?|e?y)n?|toddlers?|infants?|babies|(?:little|small)\s(?:girl|boy)s?|"
    r"flower\sgirls?|ring\sbearers?|(?:[1-9]|1[0-3])[\s-](?:years?|yrs?|saal)[\s-](?:olds?|ka|ki|ke))"
)
_KIDS_WEAR = (
    r"wear|cloth(?:es|ing)|outfits?|dress(?:es)?|kapd[ae]|kurtas?|lehengas?|ethnic|fashion|section|collection|"
    r"sherwanis?|suits?|size[sd]?"
)
_FOR_KIDS_RE = re.compile(
    rf"\bfor\s(?:(?:my|the|our|a|an|two|small|young)\s){{0,3}}{_KID}\b(?!(?:'s|’s|s'|’)?\s(?:birthday|party|school|function|wedding|annual)\b)"
    rf"|\b{_KID}(?:'s|’s|')?\s(?:\w+\s)?(?:{_KIDS_WEAR})\b"
    rf"|\b{_KID}\s(?:ke\sliye|ko)\b(?!\sbhi\b)",
    re.IGNORECASE,
)
_ADULT_TOO_RE = re.compile(
    rf"\b(?:for|and|aur|,)\s(?:me|myself|us)\b|\b(?:me|myself|family|adults?|women|men|(?:{_MEN})|(?:{_WOMEN}))\s(?:and|aur|&)\b"
    r"|\b(?:and|aur|&)\s(?:my\s)?(?:family|adults?|women|men)\b|\bke\sliye\sbhi\b",
    re.IGNORECASE,
)


def for_kids_only(text: str) -> bool:
    """True when the clothes are for a child and for nobody else."""
    text = " ".join(text.split())
    return bool(_FOR_KIDS_RE.search(text)) and not _ADULT_TOO_RE.search(text)


KIDS_ANSWER = (
    "I can't help with kids' wear yet. "
    "I can find outfits for the grown-ups: tell me who it's for and the occasion."
)
