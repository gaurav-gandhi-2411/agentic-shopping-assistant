"""Deterministic grounding checker for assistant text (Wave 1 item W10, E5).

    check(assistant_text, shown_items, user_text="", extra_amounts=()) -> list[Violation]

Pure function, no I/O, no LLM. Every price / size / stock / discount / delivery claim in
`assistant_text` must be backed by a field of an item that was actually SHOWN (card data), or be
one of two narrow exemptions (below). Anything else is a Violation.

Item fields consulted (all optional; a missing field means "no data", so a claim that needs it is
a violation):
    price_inr, display_name / prod_name / detail_desc (name + description text),
    sizes (list[str]), in_stock (bool), stock_count (int), discount_pct (float), mrp_inr (float),
    delivery_days (int | [min, max]), free_shipping (bool).
Today's catalogue carries only price_inr (no sizes, stock, discount or delivery fields), so any
size/stock/discount/delivery claim is a violation today. The fields are honoured so that W11d
(live price/availability) can back claims without changing this checker.

Exemptions (both narrow, both tested):
  1. BUDGET ECHO: a money amount equal (+-1 INR) to an amount the USER stated, in a budget-context
     phrase ("under X", "within X", "your X budget", "between X and Y"). Never covers an amount
     attributed to an item ("the Riviera at X" is still checked against the item's price).
  2. DENIAL ECHO: a claim inside a sentence that disclaims ("I don't have ...", "can't confirm
     ...", "check the product page") is allowed when the claim keyword is bare (no number), or
     when its number/term appears in the user's own text. An invented number inside a denial
     ("we don't have the 40% off deal") is still a violation.

Known limits (see tests/test_grounding_checker.py): prose number words beyond a small vocabulary,
claims split across sentences, and implicit price statements ("pricey") are not detected.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from src.agents.grounded_names import short_name

PRICE_TOL = 1.0  # INR; spec: "price within Rs 1"

# --------------------------------------------------------------------------- violations


@dataclass(frozen=True)
class Violation:
    """One ungrounded claim. `kind` is the category used in reports."""

    kind: str  # price | price_wrong_item | percent | discount | size | stock | delivery
    text: str  # the offending span
    start: int
    end: int
    reason: str
    sentence: str = ""


@dataclass
class _Claim:
    kind: str
    start: int
    end: int
    value: float | str | None = None  # amount (INR), percent, or normalised size / stock token
    flavour: str = ""  # extra tag, e.g. "oos", "in", "count", "material"
    budget_ctx: bool = False


def _num(c: _Claim) -> float:
    """Numeric value of a price / percent / stock-count claim.

    `_Claim.value` is a float | str | None union; those claim kinds are always built with a
    float. float() keeps the old behaviour exactly (None -> TypeError), now type-checked.
    """
    if c.value is None:
        raise TypeError(f"{c.kind} claim has no numeric value")
    return float(c.value)


# --------------------------------------------------------------------------- number parsing

# also: space / apostrophe grouped thousands ("1 299", "1’299") and dotted ones ("1.299")
_NUM = (
    r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d{1,3}(?:[’'  ]\d{3})+(?:\.\d+)?|"
    r"\d{1,3}(?:\.\d{3})+(?!\d)|\d+(?:\.\d+)?"
)
_MULT = r"(?:\s?(?:k\b|thousand\b|lakhs?\b|lacs?\b|crores?\b|cr\b|hundred\b))?"
_RUPAYE = r"rupa(?:ye|iye|iya|y)"  # Hinglish spellings: rupaye / rupaiye / rupaiya / rupay
_CUR = rf"(?:₹|\bRs\.?|\bINR(?![A-Za-z])|\bUSD\b|\bRupees?\b|\b{_RUPAYE}\b|[$€£])"
_CUR_SUFFIX = (
    rf"(?:\s*/[-=]|\s*{_RUPAYE}\b|\s*rupees?\b|\s*rs\b\.?|\s*inr\b|\s*bucks\b|\s*dollars?\b|\s*usd\b)"
)
_MULT_VAL = {
    "k": 1e3, "thousand": 1e3, "hundred": 1e2, "lakh": 1e5, "lakhs": 1e5, "lac": 1e5,
    "lacs": 1e5, "crore": 1e7, "crores": 1e7, "cr": 1e7,
}
_WORD_NUM = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
    "ninety": 90,
}

_PRICE_CUES = (
    r"(?:priced?(?:\s+(?:at|around|about|of|is))?|costs?|costing|worth|pay(?:ing)?|mrp|"
    r"under|below|above|within|upto|up\s+to|budget(?:\s+of)?|around|about|approx(?:imately)?\.?|"
    r"starting\s+(?:at|from)|starts\s+(?:at|from)|less\s+than|more\s+than|at\s+most|at\s+least|"
    r"max(?:imum)?|between|only|just|sirf|for|at|from|over)"
)
# Cue words after which an amount is a *constraint* (user-style budget) rather than a price.
_BUDGET_WORDS = re.compile(
    r"\b(?:under|below|within|upto|up\s+to|budget|less\s+than|more\s+than|at\s+most|at\s+least|"
    r"max(?:imum)?|between|limit|cap|ceiling|range|above|over|around|about|approx(?:imately)?)\b",
    re.I,
)
_UNIT_AFTER = re.compile(
    r"^\s*(?:days?|hours?|hrs?|weeks?|months?|years?|minutes?|mins?|cm|mm|inch(?:es)?|in\b|"
    r"meters?|metres?|m\b|kg|gm?s?\b|grams?|pieces?|pcs|items?|options?|colou?rs?|stores?|"
    r"looks?|sizes?|%|percent|per\s*cent|ml|sets?|styles?|results?|products?|pairs?)",
    re.I,
)

_RE_PRE = re.compile(rf"(?P<cur>{_CUR})[\s:\-–]*(?P<num>{_NUM})(?P<mult>{_MULT})", re.I)
_RE_SUF = re.compile(rf"(?<![\w.,])(?P<num>{_NUM})(?P<mult>{_MULT})(?P<suf>{_CUR_SUFFIX})", re.I)
_RE_BARE = re.compile(
    rf"(?<![\w₹$€£])(?P<cue>{_PRICE_CUES})\s*(?:of\s+|is\s+|:\s*)?(?P<num>{_NUM})(?P<mult>{_MULT})"
    r"(?![\w,])",
    re.I,
)
# Cue AFTER the number: "The kurta? 1500 only." The number must be directly followed by the cue,
# so "3 options only" / "only 2 colours" (unit word in between, or < 100) never match.
_RE_TRAIL = re.compile(
    rf"(?<![\w₹$€£.,])(?P<num>{_NUM})(?P<mult>{_MULT})\s*(?:only|sirf)\b(?!\s*(?:{_NUM}))",
    re.I,
)
_RE_BARE_IS = re.compile(
    rf"(?<![\w₹$€£])(?:is|are|was|were|now|then|goes?\s+(?:up\s+)?to|runs?\s+(?:to|at)|"
    rf"sells?\s+(?:at|for)|mrp:?|price:?)\s+(?P<num>{_NUM})(?![\w,])",
    re.I,
)
_RE_ISOLATED = re.compile(rf"[(,]\s*(?P<num>{_NUM})\s*(?=[),])")
_RE_EQUALS = re.compile(rf"=\s*(?P<num>{_NUM})(?![\w,])")
_RE_WORDS = re.compile(
    r"\b(?P<w>(?:" + "|".join(_WORD_NUM) + r"))(?:\s+|-)?(?P<m>hundred|thousand|lakh|lac)\b"
    r"(?:\s+(?:and\s+)?(?P<w2>(?:" + "|".join(_WORD_NUM) + r")))?"
    r"\s*(?:rupees?|rs\b|inr\b|bucks)",
    re.I,
)
_RE_RANGE = re.compile(
    rf"\s*(?P<sep>-|–|—|to|and)\s*(?:{_CUR}\s*)?(?P<num>{_NUM})(?P<mult>{_MULT})"
    rf"(?:{_CUR_SUFFIX})?",
    re.I,
)
_RE_PCT = re.compile(r"(?<![\w.])(?P<n>\d+(?:\.\d+)?)\s*(?:%|percent\b|per\s*cent\b)", re.I)

_FABRIC = (
    r"(?:cotton|polyester|viscose|rayon|silk|linen|wool|nylon|spandex|elastane|acrylic|"
    r"lycra|modal|denim|georgette|chiffon|blend|poly|leather|satin|velvet|crepe)"
)


# ---- number words (amendment 3): "two thousand nine hundred" read like "2900" ----
_NW_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}
_NW_BIGS = {
    "hundred": 100, "thousand": 10**3, "lakh": 10**5, "lakhs": 10**5, "lac": 10**5,
    "lacs": 10**5, "crore": 10**7, "crores": 10**7,
}
_NW_ALT = "|".join(sorted([*_NW_UNITS, *_NW_BIGS], key=len, reverse=True))
_RE_NUMWORDS = re.compile(
    r"\b(?:an?\s+(?=(?:hundred|thousand|lakhs?|lacs?|crores?)\b))?"
    rf"(?:{_NW_ALT})(?:[\s\-]+(?:and[\s\-]+)?(?:{_NW_ALT}))*\b",
    re.I,
)


def _words_value(run: str) -> int:
    """Value of a number-word run ("two hundred and five" -> 205)."""
    total = cur = 0
    for tok in re.split(r"[\s\-]+", run.lower()):
        if tok in _NW_UNITS:
            cur += _NW_UNITS[tok]
        elif tok == "hundred":
            cur = (cur or 1) * 100
        elif tok in _NW_BIGS:
            total += (cur or 1) * _NW_BIGS[tok]
            cur = 0
    return total + cur


def _normalize_number_words(text: str) -> str:
    """Same-length copy of `text` with number-word runs replaced by their digits (space padded).

    Same length, so every span found in the copy points at the same characters of the original;
    the existing price / percent / count / buy-X-get-Y patterns then apply to word numbers too.
    A run whose digits would be longer than the run is left alone.
    """

    def sub(m: re.Match[str]) -> str:
        digits = str(_words_value(m.group(0)))
        return digits.ljust(len(m.group(0))) if len(digits) <= len(m.group(0)) else m.group(0)

    return _RE_NUMWORDS.sub(sub, text)


def _to_float(num: str, mult: str | None) -> float:
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", num):  # "1.299" typed as thousands
        num = num.replace(".", "")
    v = float(re.sub(r"[,’'  ]", "", num))
    m = (mult or "").strip().lower()
    return v * _MULT_VAL[m] if m in _MULT_VAL else v


def _is_id_like(num: str) -> bool:
    """Unformatted 7+ digit runs are article/SKU ids, never a bare price."""
    return "," not in num and "." not in num and len(num) >= 7


def _is_year(num: str) -> bool:
    return bool(re.fullmatch(r"(?:19[89]\d|20[0-3]\d)", num))


# --------------------------------------------------------------------------- claim extraction


def _money_claims(text: str) -> list[_Claim]:
    """All INR-style amounts (with ranges), as claims with value in rupees."""
    found: list[_Claim] = []
    taken: list[tuple[int, int]] = []

    def free(s: int, e: int) -> bool:
        return not any(s < te and e > ts for ts, te in taken)

    def add(s: int, e: int, val: float, budget: bool = False) -> None:
        taken.append((s, e))
        found.append(_Claim("price", s, e, val, budget_ctx=budget))

    def with_range(m: re.Match[str], val: float, bare_ok: bool) -> None:
        s, e = m.start(), m.end()
        add(s, e, val)
        r = _RE_RANGE.match(text, e)
        if r and (r.group("sep") != "and" or re.search(r"between\W*$", text[max(0, s - 24):s], re.I)):
            n2 = r.group("num")
            tail_has_cur = bool(re.search(_CUR, r.group(0), re.I) or re.search(_CUR_SUFFIX, r.group(0), re.I))
            rest = text[r.end():r.end() + 12]
            if (bare_ok or tail_has_cur) and not _UNIT_AFTER.match(rest):
                add(r.start("num"), r.end(), _to_float(n2, r.group("mult")))

    for m in _RE_PRE.finditer(text):
        if free(m.start(), m.end()):
            with_range(m, _to_float(m.group("num"), m.group("mult")), bare_ok=True)
    for m in _RE_SUF.finditer(text):
        if free(m.start(), m.end()) and not _UNIT_AFTER.match(text[m.end():m.end() + 10]):
            with_range(m, _to_float(m.group("num"), m.group("mult")), bare_ok=True)
    for m in _RE_BARE.finditer(text):
        num = m.group("num")
        s = m.start("num")
        if not free(s, m.end()) or _UNIT_AFTER.match(text[m.end():m.end() + 10]):
            continue
        val = _to_float(num, m.group("mult"))
        cue = m.group("cue").lower()
        if val < 100 or _is_id_like(num) or (_is_year(num) and cue.split()[0] in {"from", "over"}):
            continue
        if re.match(r"\s*(?:%|percent)", text[m.end():m.end() + 10], re.I):
            continue
        add(s, m.end(), val)
        r = _RE_RANGE.match(text, m.end())
        if r and (r.group("sep") != "and" or cue == "between"):
            v2 = _to_float(r.group("num"), r.group("mult"))
            if v2 >= 100 and not _UNIT_AFTER.match(text[r.end():r.end() + 12]):
                add(r.start("num"), r.end(), v2)
    for m in _RE_TRAIL.finditer(text):
        num = m.group("num")
        s = m.start("num")
        e = m.end("mult")
        val = _to_float(num, m.group("mult"))
        if not free(s, e) or val < 100 or _is_id_like(num) or _is_year(num):
            continue
        add(s, e, val)
    for m in _RE_WORDS.finditer(text):
        if free(m.start(), m.end()):
            base = _WORD_NUM[m.group("w").lower()] * _MULT_VAL[m.group("m").lower().rstrip("s")]
            if m.group("w2"):
                base += _WORD_NUM[m.group("w2").lower()]
            add(m.start(), m.end(), float(base))
    # verifier round 3: a bare figure in price context that no cue above caught: "is 1499",
    # "was 1999 and is now 1499", "(1499)", "Blue Kurta, 1499, is airy", "x 2 = 2998"
    for rx in (_RE_BARE_IS, _RE_ISOLATED, _RE_EQUALS):
        for m in rx.finditer(text):
            num = m.group("num")
            s, e = m.start("num"), m.end("num")
            val = _to_float(num, None)
            if (
                not free(s, e)
                or val < 100
                or val >= 1e7
                or _is_id_like(num)
                or _is_year(num)
                or _UNIT_AFTER.match(text[e : e + 10])
                or re.match(r"\s*(?:%|percent|per\s*cent|k\b|lakh|crore|thousand|hundred)", text[e : e + 12], re.I)
            ):
                continue
            add(s, e, val)
    found.sort(key=lambda c: c.start)
    return found


_SIZE_LETTERS = r"(?:XXXL|XXL|XL|XXS|XS|2XL|3XL|4XL|5XL|S|M|L)"
_RE_SIZE_CUE = re.compile(
    rf"\bsizes?\s*(?:no\.?|number|chart)?\s*[:\-]?\s*(?:is\s+|of\s+|are\s+)?"
    rf"(?P<list>(?:{_SIZE_LETTERS}|\d{{1,2}}(?:\.\d)?)(?:\s*(?:,|/|-|–|to|and|or|&)\s*"
    rf"(?:{_SIZE_LETTERS}|\d{{1,2}}(?:\.\d)?))*)\b",
    re.I,
)
_RE_SIZE_REGION = re.compile(r"\b(?:UK|US|EU|IN|IND)[\s\-]?(?P<n>\d{1,2}(?:\.\d)?)\b")
_RE_SIZE_IN = re.compile(
    rf"\b(?:in|fits?|wear(?:s|ing)?|available\s+in|comes\s+in|go\s+for|order)\s+(?:a\s+)?"
    rf"(?P<s>{_SIZE_LETTERS}(?:\s*(?:,|/|and|or|&)\s*{_SIZE_LETTERS})*)\b(?!['’.]?\w)"
)
_RE_SIZE_MULTI = re.compile(r"(?<![\w-])(?P<s>XXXL|XXL|XL|XXS|XS|[2-5]XL)(?![\w-])", re.I)
_RE_SIZE_FREE = re.compile(r"\b(?:free|one|universal)[\s\-]?size\b", re.I)
_SIZE_WORDS = {"small": "S", "medium": "M", "large": "L"}
# Word-form sizes only after an explicit size cue ("size medium", "comes in medium"), so
# "a small pouch" or "large prints" are not read as sizes.
_RE_SIZE_WORD = re.compile(
    r"\b(?:sizes?\s+(?:of\s+|is\s+)?|(?:available|comes?)\s+in\s+(?:a\s+)?(?:size\s+)?)"
    r"(?P<x>extra[\s\-]?|x{1,2}[\s\-]?)?(?P<w>small|medium|large)\b",
    re.I,
)
_RE_FIT = re.compile(
    r"\b(?:runs?\s+(?:small|large|big|tight|true|generous|loose|snug|roomy|narrow|wide)|"
    r"true\s+to\s+size|fits?\s+true|size\s+(?:up|down)|order\s+a\s+size|tts)\b",
    re.I,
)
_RE_STOCK = re.compile(
    r"(?P<oos>\bout[\s\-]of[\s\-]stock\b|\bsold[\s\-]out\b|\bunavailable\b|\bnot\s+available\b|"
    r"\bno\s+longer\s+available\b|\bcurrently\s+unavailable\b)"
    r"|(?P<ins>\bin[\s\-]stock\b|\bback\s+in\s+stock\b|\brestock(?:ed|ing)?\b|"
    r"\bready\s+to\s+ship\b|\bcurrently\s+available\b|\bavailable\s+(?:now|right\s+now|today)\b|"
    r"\bstock\s+(?:is\s+)?(?:low|limited|available)\b|\blow\s+stock\b|\blimited\s+stock\b|"
    r"\bselling\s+fast\b|\balmost\s+(?:gone|sold)\b|\bfew\s+(?:pieces?\s+)?left\b|"
    r"\blast\s+few\b|\bhurry\b|"
    # availability phrased without the word (verifier round 3)
    r"\bin\s+the\s+warehouse\b|\bon\s+the\s+shel(?:f|ves)\b|\bstill\s+around\b|\bup\s+for\s+grabs\b|"
    r"\bwaiting\b|\bawaits?\b|\bcan\s+be\s+(?:ordered|yours|had|bought)\b|"
    r"\b(?:obtainable|purchasable|buyable|procurable|plentiful|abundant(?:ly)?)\b|"
    r"\bplenty\s+(?:remain\w*|left|of\s+stock|available)\b|"
    r"\b(?:easy|simple|a\s+breeze)\s+to\s+(?:get|find|buy|order)\b|"
    r"\blots?\s+(?:of\s+)?(?:\w+\s+)?available\b|\bsizes?\s+(?:are\s+)?available\b|"
    r"\bstill\s+in\s+(?:stock|store)\b|\bavailable\s+in\s+(?:all|every|most)\b)"
    r"|(?P<cnt>\b(?:only\s+)?(?<![\w.])(?P<n>\d+)\s+(?:pieces?|pcs|units?|items?|sets?|pairs?)?\s*"
    r"(?:left|remaining|in\s+stock|available)\b|\blast\s+(?P<n2>\d+)\b)",
    re.I,
)
_RE_DISCOUNT = re.compile(
    r"\b(?:discount(?:s|ed)?|on\s+sale|sale\s+price|sale|clearance|markdowns?|coupons?|"
    r"promo(?:\s+code)?|cash\s*back|bogo|buy\s+one\s+get\s+one|price\s+(?:drop|cut)|"
    r"reduced\s+price|deals?|bargains?|offers?\s+(?:on|of)|savings?|save\s+(?:up|big|money)|"
    r"(?:half|third|quarter)[\s\-]+(?:the\s+)?(?:price|cost|off)|\b2\s+for\s+1|"
    r"flat\s+\d+|special\s+offer|limited[\s\-]time\s+offer|\d+\s*%?\s*off|"
    r"buy\s+\d+\s+get\s+\d+(?:\s+free)?|b\dg\d)\b"
    r"|(?:save|saves|saving)\s+(?:up\s+to\s+)?(?:rs\.?|₹)\s*\d[\d,]*"
    r"|(?:rs\.?|₹)\s*\d[\d,]*\s*off\b"
    r"|[½¼¾⅓⅔⅛]\s*(?:the\s+)?(?:price|cost|off)\b",
    re.I,
)
_RE_DELIVERY = re.compile(
    r"\b(?:free\s+(?:shipping|delivery|returns?|exchange|cod)|complimentary\s+(?:shipping|delivery)|"
    # every form of deliver*: the figurative "delivers <quality noun>" is lifted out afterwards by
    # _figurative_delivers (verifier rounds 2-3), never by a lookahead here
    r"cash\s+on\s+delivery|cod\b|delivery|deliver(?:s|ed|ing|able)?\b|deliverable|courier|parcels?|"
    r"ship(?:s|ped|ping|ment)?|dispatch(?:ed|es)?|"
    r"arriv(?:e|es|ing|al)|express|next[\s\-]day|same[\s\-]day|return\s+policy|returnable|"
    r"\d+[\s\-]days?\s+returns?|easy\s+returns?|hassle[\s\-]free\s+(?:exchange|returns?)|"
    r"pan[\s\-]india|pick(?:ing)?\s+(?:\w+\s+){0,4}up\s+(?:at|in|from|today|tomorrow|yourself)\b|"
    r"at\s+the\s+(?:store|shop|outlet)|"
    r"pick[\s\-]?up\s+(?:today|tomorrow|in[\s\-]store|available|at\s+(?:the\s+)?store)|"
    r"available\s+for\s+pick[\s\-]?up|"
    r"(?:in[\s\-]store|store|curbside)\s+pick[\s\-]?up|click\s*(?:and|&)\s*collect|"
    # reach / landing / door wording (verifier round 3: 'will land by', 'reaches you in', ...)
    r"will\s+(?:land|arrive|reach)|(?:reach|reaches|reached|reaching)\s+(?:you|your)|lands?\s+by|"
    r"at\s+your\s+(?:door|doorstep|home)|on\s+(?:its|the)\s+way|"
    r"orders?\s+(?:go|goes|are\s+sent)\s+out|"
    r"by\s+(?:mon|tues|wednes|thurs|fri|satur|sun)day|by\s+(?:tomorrow|tonight|tmrw)|"
    r"you(?:'ll|’ll|\s+will)\s+(?:get|receive)\s+[^.!?]{0,60}?\b(?:by|within|in)\s+\w+)\b",
    re.I,
)
_RE_DAYS = re.compile(
    r"(?<![\w.])(?P<a>\d+)(?:\s*(?:-|–|to)\s*(?P<b>\d+))?\s*(?:business\s+|working\s+)?"
    r"(?P<u>days?|hours?|hrs?|weeks?)\b",
    re.I,
)

# Words that, in a sentence, make a delivery keyword a delivery *claim* for day counts.
_DELIVERY_CTX = re.compile(r"\b(?:deliver|ship|dispatch|arriv|return|exchange|refund)", re.I)

_DENIAL = re.compile(
    r"\b(?:i\s+(?:do\s*n[o']t|don['’]t|do\s+not|can[’']?t|cannot|can\s+not|couldn['’]t|"
    r"could\s+not|am\s+(?:not\s+able|unable)|have\s+no|lack)|"
    r"(?:do\s*n[o']t|don['’]t|does\s*n[o']t|doesn['’]t|did\s*n[o']t|didn['’]t)\s+"
    r"(?:have|list|show|carry|include|know|track|provide|offer|display|filter)|"
    r"no\s+(?:data|info|information|details|way\s+to)|unable\s+to|not\s+able\s+to|"
    r"(?:isn['’]t|aren['’]t|is\s+not|are\s+not|wasn['’]t)\s+(?:listed|shown|available\s+in\s+the\s+data|"
    r"provided|something\s+i)|not\s+(?:listed|shown)|"
    r"check\s+(?:the\s+)?(?:product|store|brand|retailer|seller|pdp|site|website|page|link)|"
    r"(?:confirm|verify)\s+(?:on|with|at)\s+the)\b",
    re.I,
)


_CLAUSE_SPLIT = re.compile(r"\b(?:but|however|though|although|yet|whereas)\b|;", re.I)


def _clause_denials(sent: str) -> list[tuple[int, int, bool]]:
    """(start, end, has_denial_cue) for each clause of `sent`.

    Clauses are split on but/however/though/yet/;  so "I can't see stock, but it says in stock"
    does not let the second clause borrow the first clause's disclaimer. Computed once per
    sentence (it used to run per claim, which was quadratic on claim-dense input).
    """
    out: list[tuple[int, int, bool]] = []
    lo = 0
    for m in _CLAUSE_SPLIT.finditer(sent):
        out.append((lo, m.start(), bool(_DENIAL.search(sent[lo:m.start()]))))
        lo = m.end()
    out.append((lo, len(sent) + 1, bool(_DENIAL.search(sent[lo:]))))
    return out


def _in_denial(clauses: list[tuple[int, int, bool]], pos: int) -> bool:
    """Whether offset `pos` sits in a clause that carries a denial cue."""
    return any(lo <= pos < hi and den for lo, hi, den in clauses)


def _sentences(text: str) -> list[tuple[int, int]]:
    """Sentence spans. Splits on [.!?] before a capital/quote and on newlines.

    Does not split on "Rs. 1,499" or decimals (the next char after the dot is a digit/space+digit).
    """
    spans: list[tuple[int, int]] = []
    start = 0
    for m in re.finditer(r"[.!?]+(?=\s+[A-Z\"“*_(\[])|\n+", text):
        if re.search(r"(?:^|[^a-z])(?:rs|no|approx)$", text[: m.start()].rstrip().lower()):  # whole word only: "dollars." ends a sentence
            continue
        spans.append((start, m.end()))
        start = m.end()
    spans.append((start, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()]


def _extract_claims(text: str) -> list[_Claim]:
    """Every price / percent / size / stock / discount / delivery claim in `text`."""
    text = _normalize_number_words(text)  # amendment 3: word numbers read like digits
    claims: list[_Claim] = _money_claims(text)
    price_spans = [(c.start, c.end) for c in claims]

    def over_price(s: int, e: int) -> bool:
        return any(s < pe and e > ps for ps, pe in price_spans)

    for m in _RE_PCT.finditer(text):
        tail = text[m.end():m.end() + 14]
        head = text[max(0, m.start() - 14):m.start()]
        n = float(m.group("n"))
        is_disc = bool(
            re.match(r"\s*(?:off|discount|sale|cash\s*back|savings?|less|cheaper|lower|reduction)\b", tail, re.I)
            or re.search(r"(?:flat|upto|up\s+to|save|extra|additional|get|enjoy|min(?:imum)?|"
                         r"maximum|max)\s*$", head, re.I)
        )
        material = bool(re.match(rf"\s*(?:\w+\s+)?{_FABRIC}\b", tail, re.I))
        end = m.end()
        word = re.match(r"\s*(?:off|discount|sale|cash\s*back|savings?)\b", tail, re.I)
        if word:  # "20% off" / "20% discount" is one claim, so the keyword is not reported twice
            end += word.end()
        claims.append(_Claim("percent", m.start(), end, n,
                             flavour="discount" if is_disc else ("material" if material else "other")))
    for m in _RE_SIZE_CUE.finditer(text):
        lst = m.group("list")
        base = m.start("list")
        for t in re.finditer(rf"{_SIZE_LETTERS}|\d{{1,2}}(?:\.\d)?", lst, re.I):
            claims.append(_Claim("size", base + t.start(), base + t.end(), t.group(0).upper()))
    for m in _RE_SIZE_REGION.finditer(text):
        claims.append(_Claim("size", m.start(), m.end(), m.group(0).upper().replace(" ", "")))
    for m in _RE_SIZE_IN.finditer(text):
        for t in re.finditer(_SIZE_LETTERS, m.group("s")):
            claims.append(
                _Claim("size", m.start("s") + t.start(), m.start("s") + t.end(), t.group(0).upper())
            )
    for m in _RE_SIZE_MULTI.finditer(text):
        claims.append(_Claim("size", m.start("s"), m.end("s"), m.group("s").upper()))
    for m in _RE_SIZE_WORD.finditer(text):
        prefix = (m.group("x") or "").strip(" -").lower()  # "extra" / "x" / "xx"
        letter = ("X" if prefix == "extra" else prefix.upper()) + _SIZE_WORDS[m.group("w").lower()]
        claims.append(_Claim("size", m.start("x") if m.group("x") else m.start("w"), m.end("w"), letter))
    for m in _RE_SIZE_FREE.finditer(text):
        claims.append(_Claim("size", m.start(), m.end(), "FREE", flavour="free"))
    for m in _RE_FIT.finditer(text):
        claims.append(_Claim("size", m.start(), m.end(), m.group(0).lower(), flavour="fit"))
    for m in _RE_STOCK.finditer(text):
        if m.group("cnt"):
            n = int(m.group("n") or m.group("n2"))
            claims.append(_Claim("stock", m.start(), m.end(), float(n), flavour="count"))
        else:
            claims.append(_Claim("stock", m.start(), m.end(), None,
                                 flavour="oos" if m.group("oos") else "in"))
    for m in _RE_DISCOUNT.finditer(text):
        claims.append(_Claim("discount", m.start(), m.end(), m.group(0).lower()))
    for m in _RE_DELIVERY.finditer(text):
        if m.group(0).lower() == "delivers" and _figurative_delivers(text, m.end()):
            continue
        claims.append(_Claim("delivery", m.start(), m.end(), m.group(0).lower()))
    for sent_s, sent_e in _sentences(text):
        sent = text[sent_s:sent_e]
        if _DELIVERY_CTX.search(sent):
            for m in _RE_DAYS.finditer(sent):
                s, e = sent_s + m.start(), sent_s + m.end()
                if not over_price(s, e):
                    claims.append(_Claim("delivery", s, e, m.group(0).lower(), flavour="days"))
    # A discount "N% off" / "flat N" is reported once, as the percent claim.
    pct_spans = [(c.start, c.end) for c in claims if c.kind == "percent"]
    claims = [
        c for c in claims
        if not (c.kind == "discount" and any(c.start < pe and c.end > ps for ps, pe in pct_spans))
    ]
    disc_spans = [(c.start, c.end) for c in claims if c.kind == "discount"]
    uniq: dict[tuple[str, int, int], _Claim] = {}
    for c in claims:
        if c.kind == "price" and any(c.start < de and c.end > ds for ds, de in disc_spans):
            continue
        uniq.setdefault((c.kind, c.start, c.end), c)  # two size regexes can hit the same "XL"
    return sorted(uniq.values(), key=lambda c: c.start)


# --------------------------------------------------------------------------- item helpers


def _norm(s: Any) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", str(s or "").lower()).strip()


def _name_texts(it: dict[str, Any]) -> list[str]:
    # the short name the renderer prints ("Women Brown Cotton Kurta" for "... Kurta (Brown kurta)")
    # is a candidate in its own right, so a rendered name is claimed as ONE span and a one-word
    # item literally named "Kurta" cannot take over the price that follows it
    return [
        t
        for t in (
            _norm(it.get("display_name")),
            _norm(it.get("prod_name")),
            _norm(short_name(it)),
        )
        if t
    ]


def _item_text(it: dict[str, Any]) -> str:
    return " ".join(str(it.get(k) or "") for k in ("display_name", "prod_name", "detail_desc"))


def _mentions(
    sentence: str, items: Sequence[dict[str, Any]]
) -> tuple[list[tuple[int, list[dict[str, Any]]]], list[tuple[int, int]]]:
    """(position, items) groups for items the sentence refers to by name, in text order.

    Candidate phrases per item: the full name, its first 3 words, any 2-word window (>= 8 letters).
    A longer match claims its text span; shorter matches overlapping it are dropped, so
    "MLS Pathani Suit 2PCS" is not also credited to "MLS Pathani Suit (White ...)" through their
    shared 3-word prefix. Items matching the identical span form one group (a genuine tie).
    Also returns the claimed name spans: a keyword inside an item's own name ("Diwali Sale
    Essentials") is the name, not a claim by the assistant.
    """
    low = sentence.lower()
    cands: list[tuple[int, int, int, int]] = []  # (n_words, start, end, item index)
    for idx, it in enumerate(items):
        for name in _name_texts(it):
            words = name.split()
            phrases = {name}
            if len(words) >= 3:
                phrases.add(" ".join(words[:3]))
            phrases.update(
                f"{words[i]} {words[i + 1]}" for i in range(len(words) - 1)
                if len(words[i]) + len(words[i + 1]) >= 8
            )
            for ph in phrases:
                pat = r"\b" + r"\W+".join(re.escape(w) for w in ph.split()) + r"\b"
                cands += [(len(ph.split()), m.start(), m.end(), idx) for m in re.finditer(pat, low)]
    claimed: list[tuple[int, int, int]] = []  # (n_words, start, end)
    groups: dict[tuple[int, int], set[int]] = {}
    for n, st, en, idx in sorted(cands, key=lambda c: (-c[0], c[1])):
        if any(cn > n and st < ce and en > cs for cn, cs, ce in claimed):
            continue
        claimed.append((n, st, en))
        groups.setdefault((st, en), set()).add(idx)
    groups_out = [(st, [items[i] for i in sorted(ids)]) for (st, _), ids in sorted(groups.items())]
    return groups_out, [(st, en) for _, st, en in claimed]


def _owner(pos: int, mentions: list[tuple[int, list[dict[str, Any]]]]) -> list[dict[str, Any]]:
    """The item(s) an amount at `pos` is attributed to: the nearest preceding mention
    (<= 90 chars), else the nearest following one."""
    before = [(pos - p, its) for p, its in mentions if p <= pos and pos - p <= 90]
    if before:
        return min(before, key=lambda t: t[0])[1]
    after = [(p - pos, its) for p, its in mentions if p > pos]
    return min(after, key=lambda t: t[0])[1] if after else []


def _price(it: dict[str, Any]) -> float | None:
    p = it.get("price_inr")
    return float(p) if isinstance(p, (int, float)) and not isinstance(p, bool) else None


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= PRICE_TOL


def _name_number_exempt(text: str, c: _Claim, items: Sequence[dict[str, Any]]) -> bool:
    """A bare number that is part of an item name ("Levi's 511") is a name, not a price."""
    raw = text[c.start:c.end]
    if re.search(_CUR, text[max(0, c.start - 3):c.start], re.I) or re.search(_CUR_SUFFIX, text[c.end:c.end + 8], re.I):
        return False
    m = re.search(_NUM, raw)
    if not m:
        return False
    digits = m.group(0)
    prev = re.findall(r"[A-Za-z']+", text[max(0, c.start - 24):c.start])
    prev_w = _norm(prev[-1]) if prev else ""
    for it in items:
        toks = _norm(" ".join(str(it.get(k) or "") for k in ("display_name", "prod_name"))).split()
        if digits in toks and i_adj(toks, digits, prev_w):
            return True
    return False


def i_adj(toks: list[str], digits: str, prev_w: str) -> bool:
    """True when `digits` follows `prev_w` in the item's name tokens."""
    return any(toks[i] == digits and i > 0 and toks[i - 1] == prev_w for i in range(len(toks)))


# Lead-in of a size that the reply merely repeats back as the shopper's own REQUEST: "for an XL
# kurta", "your XL kurta". Deliberately narrow: "have an XL kurta", "in XL" or "XL is available"
# assert availability and stay claims.
_SIZE_ECHO_LEAD = re.compile(r"\b(?:for|your)\s+(?:(?:an?|the|some)\s+)?$", re.I)
_SIZE_ECHO_NEXT = re.compile(r"\s+(?P<w>[A-Za-z][\w'’-]*)")
# A following word that turns the phrase into a statement about availability / fit, not a noun
# the size is modifying.
_SIZE_ECHO_STOP = frozenset(
    "is are was were will has have had fits fit comes come available in and or it they this that "
    "these those only left sold runs run size sizes".split()
)


# POSITIVE allow-list (verifier round 3): once item names, the echoed size and figures are taken
# out, a sentence may hold ONLY these words to stay exempt. Every other content word ("warehouse",
# "obtainable", "roomy", "will", "order", "have", "stock", ...) makes it a size claim. Closed on
# purpose: a false positive drops one sentence, a false negative leaks an invented claim.
_ECHO_NEUTRAL = frozenset(
    "here are is am be see check out take look at option options pick picks pair below above our "
    "top these this that those the a an for your you we us i and or with of to also then more some "
    "other another few two three four five six seven eight nine ten one both all each every any "
    "recommend recommended suggest suggested picked chosen selected handpicked curated list lineup "
    "range collection from set sets bundle under over within budget up between item items piece "
    "pieces style styles looks outfit outfits there so as if it its they them their which what who "
    "where when please let me know tell ask like love want need looking find found show showing "
    "shown choice choices try grab consider choose opt s re ll ve d m t".split()
)
_ECHO_DESCRIPTIVE = frozenset(
    "offer offers gives give features feature vibrant print prints printed pattern patterned eye "
    "catching friendly soft light airy classic elegant stylish lovely great good nice solid "
    "comfortable cozy sleek smart crisp bold bright fresh rich deep pretty beautiful gorgeous "
    "charming versatile timeless festive casual formal ethnic traditional modern trendy chic "
    "graceful polished embroidered embroidery handcrafted detail details cut blend fabric weave "
    "texture colour color shade hue tone palette occasion wedding party office everyday wear day "
    "night summer winter season sparkle shine glitter silk cotton linen wool denim satin velvet "
    "chiffon georgette rayon viscose polyester".split()
)
# "is here" / "is in" / "is out" / "is up" read as availability even though each word is neutral
_ECHO_BIGRAM_CLAIM = re.compile(
    r"\b(?:is|are|was|were)\s+(?:here|in|on|out|up|there|mine|yours|ours|yet)\b", re.I
)


def _closed_list_only(text: str) -> bool:
    """True when every word of ``text`` is neutral presentation or plain description."""
    from src.agents.grounded_names import _COLOURS, _GARMENTS

    if _ECHO_BIGRAM_CLAIM.search(text):
        return False
    allowed = _ECHO_NEUTRAL | _ECHO_DESCRIPTIVE | _COLOURS | _GARMENTS
    return all(w.lower() in allowed for w in re.findall(r"[A-Za-z]+", text))


# "delivers a sleek cut": ONLY third-person "delivers" + [article] + up to two plain words + an
# abstract quality noun, with nothing but closed-list words after it, is figurative. "We deliver",
# delivered / delivering and "delivers" + speed / order / door / place wording stay claims.
_FIG_AFTER = re.compile(
    r"\s+(?:(?:an?|the|real|true|pure|some)\s+)?"
    r"(?:(?!(?:great|good|fast|quick\w*|free|same|next|express|early|prompt\w*|order|parcel|"
    r"door\w*|within|anywhere|country|to|by|in|across)\b)[a-z'\-‐-―]+\s+){0,2}"
    r"(?:cut|polish|look|style|value|drama|elegance|comfort|shape|silhouette|sparkle|shine|"
    r"charm|appeal|impact|finish|feel|vibe|pop|punch|class|sophistication|warmth|quality|"
    r"performance|experience|statement|glamour|flair|edge|texture|detail|sleekness|durability|"
    r"balance|structure|contrast)\b",
    re.I,
)


def _figurative_delivers(text: str, end: int) -> bool:
    """Whether the "delivers" that ends at ``end`` is the figurative verb (no shipping claim)."""
    m = _FIG_AFTER.match(text, end)
    if m is None:
        return False
    stop = re.search(r"[.!?\n]", text[m.end() :])
    rest = text[m.end() : m.end() + stop.start()] if stop else text[m.end() :]
    return not re.search(r"\d", rest) and _closed_list_only(rest)


def _size_request_echo(
    sentence: str,
    start: int,
    end: int,
    size: str,
    user_text: str,
    name_spans: Sequence[tuple[int, int]] = (),
) -> bool:
    """True when a size token only repeats the size the shopper asked for, as a noun modifier.

    "For an XL kurta under 2000, the X at 1,649 ..." repeats the request; it says nothing about
    stock. Needs all of: the token is a standalone size in the shopper's own text, it follows
    "for"/"your" (+ article), the next word is a plain noun-ish word (not is/available/in...), and
    the REST of the sentence (item names removed) holds no other availability / fit / carry /
    sizing assertion. Found live (p03, 2026-12-05): the check dropped a whole sentence over this
    echo; the verifier's round showed a bare lead-in test lets "For an XL kurta, yes we have it"
    through, hence the assertion screen.
    """
    if not user_text or not re.search(
        rf"(?<![\w-]){re.escape(size)}(?![\w-])", user_text, re.I
    ):
        return False
    if not _SIZE_ECHO_LEAD.search(sentence[max(0, start - 20) : start]):
        return False
    nxt = _SIZE_ECHO_NEXT.match(sentence, end)
    if nxt is None or nxt.group("w").lower() in _SIZE_ECHO_STOP:
        return False
    rest = list(sentence)
    for lo, hi in [*name_spans, (start, end)]:  # an item's own name ("Plus Size ...") is no claim
        for k in range(max(lo, 0), min(hi, len(rest))):
            rest[k] = " "
    return _closed_list_only("".join(rest))


def _size_tokens(it: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for s in it.get("sizes") or []:
        t = str(s).upper().replace(" ", "")
        out.add(t)
        if t.isdigit():  # "UK 8" is backed by a plain "8" in the sizes field
            out.update(f"{r}{t}" for r in ("UK", "US", "EU", "IN", "IND"))
    if any(x in out for x in ("FREE", "FREESIZE", "ONESIZE", "ONE")):
        out.add("FREE")
    return out


# --------------------------------------------------------------------------- main entry


def check(
    assistant_text: str,
    shown_items: Iterable[dict[str, Any]],
    user_text: str = "",
    extra_amounts: Iterable[float] = (),
) -> list[Violation]:
    """Return every claim in `assistant_text` not backed by `shown_items`.

    Args:
        assistant_text: the full assistant output for the turn (response + rationale strings).
        shown_items: item dicts exactly as rendered on cards (ItemSummary.model_dump()).
        user_text: the user's message(s); used only for the two narrow echo exemptions.
        extra_amounts: code-computed money figures rendered with the turn (e.g. look totals).
    """
    items = [dict(it) for it in shown_items]
    if not assistant_text or not assistant_text.strip():
        return []
    claims = _extract_claims(assistant_text)
    if not claims:
        return []

    user_amounts = [
        c.value
        for c in _money_claims(_normalize_number_words(user_text or ""))
        if isinstance(c.value, float)
    ]
    user_norm = " " + _norm(user_text) + " "
    user_pcts = {c.value for c in _extract_claims(user_text or "") if c.kind == "percent"}
    extras = [float(a) for a in extra_amounts]
    all_prices = [p for p in (_price(i) for i in items) if p is not None]
    out: list[Violation] = []

    for s0, e0 in _sentences(assistant_text):
        sent = assistant_text[s0:e0]
        sc = []
        seen_kw: set[tuple[str, str]] = set()
        mentions, name_spans = _mentions(sent, items)
        for c in claims:
            if not s0 <= c.start < e0:
                continue
            if c.kind != "price" and any(
                ns <= c.start - s0 and c.end - s0 <= ne for ns, ne in name_spans
            ):
                continue  # the words are part of a shown item's own name, not a claim
            if c.kind in {"discount", "delivery"} or (c.kind == "stock" and c.flavour != "count"):
                # keyword claims: one violation per kind per sentence ("next-day delivery" = 1)
                if (c.kind, c.flavour) in seen_kw:
                    continue
                seen_kw.add((c.kind, c.flavour))
            sc.append(c)
        if not sc:
            continue
        clauses = _clause_denials(sent)
        ment = [it for _, its in mentions for it in its]
        scope = ment or items
        total_ctx = bool(re.search(r"\b(?:total|together|combined|altogether|all\s+(?:three|four|five|two)|whole\s+look|entire)\b", sent, re.I))

        def viol(c: _Claim, kind: str, reason: str) -> None:
            out.append(Violation(kind, assistant_text[c.start:c.end], c.start, c.end, reason, sent.strip()))

        for c in sc:
            denial = _in_denial(clauses, c.start - s0)
            if c.kind == "price":
                amt = _num(c)
                if _name_number_exempt(assistant_text, c, items):
                    continue
                mp = [p for p in (_price(i) for i in scope) if p is not None]
                backing = mp
                if len(mentions) > 1:  # several items named: the amount must fit the nearest one
                    own = _owner(c.start - s0, mentions)
                    backing = [p for p in (_price(i) for i in own) if p is not None] if own else mp
                backing = backing + [
                    float(i["mrp_inr"]) for i in scope if isinstance(i.get("mrp_inr"), (int, float))
                ]
                if any(_close(amt, p) for p in backing) or any(_close(amt, x) for x in extras):
                    continue
                if total_ctx and all_prices and _close(amt, sum(all_prices)):
                    continue
                if total_ctx and ment and mp and _close(amt, sum(mp)):
                    continue
                head = assistant_text[max(s0, c.start - 40):c.start]
                budget_phrase = bool(_BUDGET_WORDS.search(head[-30:])) or bool(
                    re.match(r"\s*(?:budget|range|limit|cap|ceiling|max|maximum)\b",
                             assistant_text[c.end:c.end + 12], re.I))
                if budget_phrase and any(_close(amt, u) for u in user_amounts):
                    continue
                other = [p for p in all_prices if _close(amt, p)]
                if ment and other:
                    viol(c, "price_wrong_item", f"{amt:g} is the price of a different shown item")
                elif denial and any(_close(amt, u) for u in user_amounts):
                    continue
                else:
                    viol(c, "price", f"{amt:g} INR matches no shown item price")
            elif c.kind == "percent":
                if c.flavour == "material":
                    continue
                if c.flavour == "other" and any(
                    assistant_text[c.start:c.end].replace(" ", "").lower() in _item_text(i).replace(" ", "").lower()
                    for i in scope
                ):
                    continue
                if c.flavour == "discount":
                    if any(isinstance(i.get("discount_pct"), (int, float)) and abs(float(i["discount_pct"]) - _num(c)) <= 1
                           for i in scope):
                        continue
                    mrp_ok = False
                    for i in scope:
                        p, mrp = _price(i), i.get("mrp_inr")
                        if p and isinstance(mrp, (int, float)) and mrp > p:
                            mrp_ok = mrp_ok or abs((mrp - p) / mrp * 100 - _num(c)) <= 1
                    if mrp_ok:
                        continue
                if denial and c.value in user_pcts:
                    continue
                viol(c, "percent", f"{c.value:g}% ({c.flavour}) not backed by any shown item field")
            elif c.kind == "discount":
                if denial:
                    continue
                if any(i.get("discount_pct") or i.get("mrp_inr") for i in scope):
                    continue
                viol(c, "discount", "discount/sale language with no discount field on any shown item")
            elif c.kind == "size":
                tokens = [_size_tokens(i) for i in scope]
                if c.flavour == "fit":
                    if not denial:
                        viol(c, "size", "fit/size-run claim; no fit data exists")
                    continue
                if denial and (str(c.value).lower() in user_norm or str(c.value).lower().replace("uk", "") in user_norm):
                    continue
                if any(str(c.value) in t for t in tokens):
                    continue
                if c.flavour == "" and _size_request_echo(
                    sent, c.start - s0, c.end - s0, str(c.value), user_text, name_spans
                ):
                    continue  # the reply repeats the shopper's own size request, no stock claim
                if c.flavour == "free" and any("FREE" in t for t in tokens):
                    continue
                if denial and c.flavour == "free":
                    continue
                viol(c, "size", f"size {c.value} not in the sizes field of any (mentioned) shown item")
            elif c.kind == "stock":
                if c.flavour == "count":
                    if any(i.get("stock_count") == int(_num(c)) for i in scope):
                        continue
                elif c.flavour == "oos":
                    if any(i.get("in_stock") is False for i in scope):
                        continue
                else:
                    if any(i.get("in_stock") is True for i in scope):
                        continue
                if denial:
                    continue
                viol(c, "stock", "stock statement not backed by in_stock/stock_count on a shown item")
            elif c.kind == "delivery":
                if denial:
                    continue
                if c.flavour == "days":
                    nums = [int(x) for x in re.findall(r"\d+", assistant_text[c.start:c.end])[:2]]
                    ok = False
                    for i in scope:
                        d = i.get("delivery_days")
                        dd = [d] if isinstance(d, int) else list(d or [])
                        if dd and nums and all(n in dd or (len(dd) == 2 and dd[0] <= n <= dd[1]) for n in nums):
                            ok = True
                    if ok:
                        continue
                elif re.search(r"free", str(c.value)) and any(i.get("free_shipping") is True for i in scope):
                    continue
                elif any(i.get("delivery_days") is not None or i.get("free_shipping") is not None for i in scope) and not re.search(r"free", str(c.value)):
                    continue
                viol(c, "delivery", "delivery/shipping/return statement with no item field to back it")
    return sorted(out, key=lambda v: v.start)
