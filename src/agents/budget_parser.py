"""The most a shopper wants to pay, read from the message without a model.

Rules and acceptance: evals/budget/ACCEPTANCE.md. In short: the stated amount, exactly; the upper end of a range;
never a minimum. An amount with a currency sign or a multiplier (8k, 1 lakh) counts by itself. A plain number counts
only next to a budget word, because it can also be a size, a year or a number of guests.
"""

from __future__ import annotations

import re

_HUNDRED, _THOUSAND, _LAKH = 100, 1_000, 100_000
_MULTIPLIERS = {
    "k": _THOUSAND, "thousand": _THOUSAND, "hazaar": _THOUSAND, "hazar": _THOUSAND, "hajar": _THOUSAND,
    "hajaar": _THOUSAND, "lakh": _LAKH, "lakhs": _LAKH, "lac": _LAKH, "lacs": _LAKH, "hundred": _HUNDRED, "sau": _HUNDRED,
}  # fmt: skip
_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "a": 1, "ek": 1, "do": 2, "teen": 3,
    "char": 4, "chaar": 4, "paanch": 5, "panch": 5, "chhe": 6, "saat": 7, "aath": 8, "das": 10, "pandrah": 15, "bees": 20,
    "pachas": 50, "dedh": 1.5, "dhai": 2.5,
}  # fmt: skip
MIN_PLAIN = 100  # a plain number below this is a size or a count, never a price
MAX_AMOUNT = 10_000_000  # above it: a phone number or a code
YEARS = range(2020, 2040)
WINDOW = 80  # characters of context on each side; also keeps the running time linear in the message length

_CUR = r"(?:₹|rs\b\.?|rs\.?(?=\s*\d)|inr\b|inr(?=\d)|rupees?\b)"
_MULT = r"(?:" + "|".join(sorted(_MULTIPLIERS, key=len, reverse=True)) + r")"
_DIGITS = r"(?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d+)?"


def _amount(i: int) -> str:
    """One amount: currency, digits and multiplier, or a number word with a multiplier."""
    return (
        rf"(?P<cur{i}>{_CUR})?\s*(?:(?P<num{i}>{_DIGITS})(?:\s*(?P<mul{i}>{_MULT}))?(?!(?!(?:rs|inr|rupees?)\b)[a-z0-9])"
        rf"|\b(?P<word{i}>{'|'.join(_WORDS)})\s+(?P<wmul{i}>{_MULT})\b)"
    )


# "under3k", "budget-3000" and "1.5L" (a lakh only next to a budget word: 3L is also a size)
_GLUED_RE = re.compile(r"\b(under|below|upto|max|within|around|budget)\s*[-=:]?\s*(?=[₹\d])", re.IGNORECASE)
_L_RE = re.compile(
    r"((?i:\b(?:under|below|upto|up\s+to|max|within|around|budget)\b|₹|\brs\b\.?)\s*\d{1,2}(?:\.\d+)?)\s?L\b"
    r"|(?<![\w.])(\d{1,2}(?:\.\d+)?)\s?L\b(?=\s+(?i:budget|max|tak|ke\s+andar)\b)"
)
# Not inside a word, a code, a longer number or a price in another currency.
_START = r"(?<![a-z0-9$€£#'./-])"
_POST = r"(?:\s*(?P<post>/-|rs\b\.?|inr\b|rupees?\b|rupaye\b|rupay\b|rupaiye\b|bucks\b))?"
_AMOUNT_RE = re.compile(
    rf"{_START}{_amount(1)}(?:\s*(?:-|–|—|to\b|and\b|aur\b|se\b)\s*{_amount(2)})?{_POST}", re.IGNORECASE
)
_SINGLE_RE = re.compile(rf"{_START}{_amount(1)}{_POST}", re.IGNORECASE)

_FILL = r"(?:\s|:|=|-|~|\b(?:is|of|the|a|an|only|just|about|around|approx|approximately|roughly|nearly|like|say)\b)*$"
# What stands directly before a plain number.
_BEFORE_RE = re.compile(
    r"\b(?:under|below|less\s+than|lesser\s+than|cheaper\s+than|lower\s+than|up\s*to|till|max(?:imum)?|within|between|at\s+most"
    r"|(?:zyada|jyada|zada)\s+se\s+(?:zyada|jyada|zada)|around|about|approx(?:imately)?|roughly|limit|cap|spend(?:ing)?|pay|afford|price[ds]?|cost(?:s|ing)?|range|inside)\b\.?"
    + _FILL,
    re.IGNORECASE,
)
# "my budget for the lehenga is 15000": a few words may stand between, but no other number or sentence.
_BUDGET_BEFORE_RE = re.compile(r"\b(?:budget|budjet|bajat|bajet)\b(?![\s-]*friendly)(?:[^\d.;?!]|(?<!\d)\d{1,2}(?=\s)){0,40}$", re.IGNORECASE)
_END_AFTER_RE = re.compile(r"\s*(?:$|[,.;?!]|please\b|for\b)", re.IGNORECASE)
_AFTER_RE = re.compile(
    r"\s*[,(]?\s*(?:(?:ka|ki|ke|is\s+my|is\s+the|is)\s+)?(?:max(?:imum)?|budget|budjet|bajat|bajet|range|total|limit|or\s+less|or\s+under|or\s+below|and\s+under|and\s+below"
    r"|only|tops|to\s+spend|hai|tak|andar|under|neeche|niche|se\s+(?:kam|neeche|niche|sasta|sasti|saste))\b(?!\W{0,5}(?:₹|rs\b\.?\s*)?\d)"
    r"|\s*(?:mein|me|wala|wali|waala|waali|wale|ki|ka|ke)\b",
    re.IGNORECASE,
)

_NOT = r"(?:not|no|nothing|never|without|don'?t|dont|can'?t|cannot|shouldn'?t|won'?t|nahi|nahin)"
_FLOOR = (
    r"(?:above|over|more\s+than|greater\s+than|higher\s+than|beyond|exceed(?:s|ing)?|upwards\s+of|at\s*least|min(?:imum)?"
    r"|starting(?:\s+(?:from|at|price))?|from|kam\s+se\s+kam)"
)
_FLOOR_BEFORE_RE = re.compile(rf"\b{_FLOOR}\b\.?{_FILL}", re.IGNORECASE)
_RANGE_FROM_RE = re.compile(r"\b(?:starting\s+)?from\s*$", re.IGNORECASE)  # "from 2k to 5k" has an upper end
_CEILING_BEFORE_RE = re.compile(
    rf"\b{_NOT}\b(?:\s+[a-z]+){{0,3}}?\s+(?:above|over|more\s+than|greater\s+than|higher\s+than|beyond|exceed(?:ing)?){_FILL}",
    re.IGNORECASE,
)
_NOT_UNDER_RE = re.compile(
    rf"\b(?:(?:not|no|never|nothing)|(?:do\s+not|don'?t|never)\s+(?:show|send|give|want|include)(?:\s+(?:me|us|anything|any))*)"
    rf"\s+(?:less|lesser|lower|cheaper|under|below)(?:\s+than)?{_FILL}",
    re.IGNORECASE,
)
_NOT_LESS_AFTER_RE = re.compile(
    r"\s*(?:se|ke)\s+(?:kam|neeche|niche)\s+(?:ka\s+|ki\s+|ke\s+)?(?:nahi|nahin|na|not|mat)\b", re.IGNORECASE
)
_FLOOR_AFTER_RE = re.compile(
    r"\s*(?:\+|plus\b(?!\s*size)|(?:or|and)\s+(?:more|above|up|over)\b|onwards?\b|minimum\b|se\s+(?:zyada|jyada|zada|upar|uper)\b"
    r"|ke\s+(?:upar|uper|aage)\b)(?!\s*(?:nahi|nahin|na|not|mat)\b)",
    re.IGNORECASE,
)
_NOT_MORE_AFTER_RE = re.compile(
    r"\s*(?:se|ke)\s+(?:zyada|jyada|zada|upar|uper)\s+(?:ka\s+|ki\s+|ke\s+)?(?:nahi|nahin|na|not|mat)\b", re.IGNORECASE
)

# A number that measures or counts something else.
_UNIT_AFTER_RE = re.compile(
    r"\s*-?\s*(?:%|percent\b|per\s*cent\b|°|\"|'|”|’|(?:cms?|mm|inch(?:es)?|ft|feet|foot|kgs?|kilos?|gms?|gsm|grams?|lbs?|yards?|yds?"
    r"|met(?:re|er)s?|mtrs?|km|kms|miles?|years?|yrs?|saal|days?|din|weeks?|months?|mahine|hours?|hrs?|hours|minutes?|mins?"
    r"|am|pm|baje|o'?clock|people|persons?|guests?|log|logon|members?|friends|bridesmaids|groomsmen|baraatis?|invitees|attendees"
    r"|students|employees|staff|pcs?|pieces?|pairs?|colou?rs?|threads?|counts?|tc|denier|degrees?|celsius|calories|steps"
    r"|followers|subscribers|likes|views|reviews|ratings?|stars?|sequins?|stones?|beads?|crystals?|mirrors?|photos?|pictures"
    r"|stores?|brands?|options|designs|styles|products|items|bust|waist|chest|hips?|lpa|salary|dollars?|usd|euros?|pounds?|gbp"
    r"|aed|dirhams?|run|marathon|race|walk|jog|resolution|video|tv|screen)\b)",
    re.IGNORECASE,
)
_EVENT_AFTER_RE = re.compile(r"\s*(?:[a-z]+\s+){0,2}(?:run|marathon|race|walkathon)\b", re.IGNORECASE)
_EVENT_BEFORE_RE = re.compile(r"\b(?:run|running|jog|jogging|race|marathon)\s+(?:(?:a|an|the|my)\s+)?$", re.IGNORECASE)
_KARATS = frozenset({9, 10, 14, 18, 20, 22, 24})
_GOLD_AFTER_RE = re.compile(r"\s*(?:[a-z]+\s+)?(?:gold|karat|carat|kt|diamond|plated|jewell?ery)\b", re.IGNORECASE)
_GOLD_BEFORE_RE = re.compile(r"\bgold\s+$", re.IGNORECASE)
_OFF_AFTER_RE = re.compile(r"\s*(?:ka\s+|ki\s+)?(?:off|discount|cashback|coupon|voucher|gift\s*card|chhoot)\b", re.IGNORECASE)
_OFF_BEFORE_RE = re.compile(r"\b(?:flat|save|saving|discount\s+of|cashback\s+of|off)\s*$", re.IGNORECASE)
_ID_BEFORE_RE = re.compile(
    r"\b(?:size|sizes|uk|us|eu|no|number|nos|code|style|sku|pin|pincode|zip|article|item|model|order|id|phone|mobile|age|aged|height"
    r"|weight|waist|chest|bust|hips?|shoulder|length|levis|levi's)\b\.?"
    r"(?:\s|:|#|\b(?:is|of|no|number|under|below|around|about|up\s*to|max|between|within|less\s+than)\b)*$",
    re.IGNORECASE,
)
_INCOME_BEFORE_RE = re.compile(r"\b(?:salary|earn(?:s|ing)?|income|package|won)\s+(?:is\s+|of\s+)?$", re.IGNORECASE)
_THAT_ONE_RE = re.compile(r"\b(?:this|that)\s*$", re.IGNORECASE)  # "is this ₹4,999 kurta cotton": a product, not a budget


# The part of the message that holds the amount is about something else than what to buy: the shop's terms, taking a
# budget back, or the price of a product that is already there. Every other stated amount counts: a budget that is missed
# shows products the shopper cannot pay, one too many shows fewer products.
_CLAUSE_END_RE = re.compile(r"[?!;\n]|[.,](?!\d)|\b(?:also|but\s+show)\b", re.IGNORECASE)
_NO_BUDGET_CLAUSE_RE = re.compile(
    # A question about the terms. "Return gift under 500" and "need delivery by friday, under 2000" are requests.
    r"\b(?:(?:is|are|do|does|what|how|when|kya)\b.*\b(?:returns?(?!\s+gifts?)|returned|returnable|refunds?|refundable|exchanges?"
    r"|shipping|deliver(?:y|ed)?|cod|emi|orders)"
    r"|(?:shipping|delivery)\s+on\s+orders|policy|charges?|fees?|gst|customs"
    r"|cancel|ignore|forget|undo|scrap|remove|(?:drop|clear)(?!.*\bto\b)|no\s+budget|anything\s+but"
    r"|have\s+to\s+pay|had\s+to\s+pay|pay\b.*\b(?:now|online|later|upfront|advance)"
    r"|(?:is|was|are|were)\s+(?:it|this|that|these|those|the\s+(?:price|cost|first|second|third|last))"
    r"|(?:it|this|that|one|first|second|third|last)\s+(?:costs?|was|is\s+priced))\b",
    re.IGNORECASE,
)


def _clause(text: str, start: int, end: int) -> str:
    """The part of the message between punctuation that holds the amount."""
    left = max((m.end() for m in _CLAUSE_END_RE.finditer(text, max(start - WINDOW, 0), start)), default=max(start - WINDOW, 0))
    right = _CLAUSE_END_RE.search(text, end)
    return text[left : min(right.start() if right else len(text), end + WINDOW)]


def _value(m: re.Match[str], i: int, fallback: str | None = None) -> tuple[float, str | None]:
    """(amount in rupees, its multiplier). ``fallback``: the multiplier of the other end of a range."""
    if m[f"word{i}"]:
        mult = m[f"wmul{i}"].lower()
        return _WORDS[m[f"word{i}"].lower()] * _MULTIPLIERS[mult], mult
    mult = (m[f"mul{i}"] or "").lower() or None
    return float(m[f"num{i}"].replace(",", "")) * _MULTIPLIERS.get(mult or fallback or "", 1), mult


def _range_end(m: re.Match[str]) -> tuple[float, bool, bool] | None:
    """(upper end, multiplier or currency seen, plain range that is a price by itself), or None for no range."""
    if not (m["num2"] or m["word2"]):
        return None
    _, first = _value(m, 1)
    high, second = _value(m, 2, first)
    low, _ = _value(m, 1, second)
    if low >= high:
        return None
    marked = bool(first or second or m["cur1"] or m["cur2"] or m["post"])
    return high, marked, low >= 500 and not _is_year(high)


def _is_year(value: float) -> bool:
    return value in YEARS and value % 50 != 0


def _qualifies(text: str, start: int, end: int, value: float, *, marked: bool, alone: bool, is_range: bool) -> bool:
    """Is the amount at ``text[start:end]`` the most the shopper wants to pay?"""
    before, after = text[max(start - WINDOW, 0) : start], text[end : end + WINDOW]
    if not 0 < value <= MAX_AMOUNT:
        return False
    if _NO_BUDGET_CLAUSE_RE.search(_clause(text, start, end)):
        return False
    if _OFF_AFTER_RE.match(after) or _OFF_BEFORE_RE.search(before):
        return False
    if _UNIT_AFTER_RE.match(after) or _INCOME_BEFORE_RE.search(before) or _THAT_ONE_RE.search(before):
        return False
    ceiling = bool(_CEILING_BEFORE_RE.search(before) or _NOT_MORE_AFTER_RE.match(after))
    floor = _FLOOR_BEFORE_RE.search(before) and not (is_range and _RANGE_FROM_RE.search(before))
    if _NOT_UNDER_RE.search(before) or _NOT_LESS_AFTER_RE.match(after) or (floor and not ceiling):
        return False
    lead = ceiling or bool(_BEFORE_RE.search(before) or _BUDGET_BEFORE_RE.search(before))
    if not lead and _FLOOR_AFTER_RE.match(after):
        return False
    named = lead or bool(_AFTER_RE.match(after))
    if marked:
        return named or not _is_event_or_karat(before, after, value)
    if value < MIN_PLAIN or _is_year(value) or _ID_BEFORE_RE.search(before):
        return False
    # "kurta 1000-1500" is a price range, "1000-1500 butis" and "the 1995-2005 reunion" are not.
    return named or (alone and bool(_END_AFTER_RE.match(after)))


def _is_event_or_karat(before: str, after: str, value: float) -> bool:
    """A 10k run, or 24k gold."""
    if _EVENT_AFTER_RE.match(after) or _EVENT_BEFORE_RE.search(before):
        return True
    karat = value / _THOUSAND in _KARATS
    return karat and bool(_GOLD_AFTER_RE.match(after) or _GOLD_BEFORE_RE.search(before))


def parse_budget(message: str) -> int | None:
    """The stated upper budget in rupees, or None when the message states none."""
    message = _GLUED_RE.sub(r"\1 ", message)
    message = _L_RE.sub(lambda m: f"{m[1] or m[2]} lakh", message)
    pos = 0
    while m := _AMOUNT_RE.search(message, pos):
        found = _range_end(m)
        if found:
            value, marked, alone = found
            if _qualifies(message, m.start(), m.end(), value, marked=marked, alone=alone, is_range=True):
                return round(value)
            pos = m.end()
            continue
        one = _SINGLE_RE.match(message, m.start())
        if one is None:  # the text before the match decides whether it may start here
            pos = m.start() + 1
            continue
        value, mult = _value(one, 1)
        marked = bool(mult or one["cur1"] or one["post"])
        if _qualifies(message, one.start(), one.end(), value, marked=marked, alone=False, is_range=False):
            return round(value)
        pos = one.end()
    return None


# "make it 2000", "ok 1500 then": the only words that may stand around a plain number that replaces a budget.
_REPLACING = frozenset(
    "make it to ok okay now just please pls plz no yes actually lets let say try sorry instead and then so hmm bas rs inr i we me my"
    " can do go up down reduce lower raise increase decrease change bump stretch cut bring bhai yaar thanks karo kar kardo".split()
)
_NUMBER_RE = re.compile(_DIGITS)
_OTHER_SCRIPT_RE = re.compile(r"[^\W\d_a-z]", re.IGNORECASE)  # letters whose words are not in _REPLACING


def replacement(message: str) -> int | None:
    """The new budget in a message that is little more than a plain number ("make it 1000"). Only for a conversation
    that has a budget: without one the number could be anything."""
    if _OTHER_SCRIPT_RE.search(message) or set(re.findall(r"[a-z]+", message.lower())) - _REPLACING:
        return None
    numbers = _NUMBER_RE.findall(message)
    if len(numbers) != 1:
        return None
    value = parse_budget(f"under {numbers[0]}")
    # Six digits that are no round amount: a pin code.
    return None if value and value >= _LAKH and value % _THOUSAND else value
