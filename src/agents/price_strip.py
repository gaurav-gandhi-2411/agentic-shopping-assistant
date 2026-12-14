"""Strip post-processor: free prose without price, discount, size, stock or delivery claims.

The third arm of the PR #148 re-run (docs/grounding-v5-acceptance.md, AMENDMENT 5, widened by
AMENDMENT 6 to delivery and stock-availability claims). It is independent of grounded rendering:
the reply is the model's own prose (``GROUNDED_RENDERING=0`` behaviour) and this module removes
whatever the deterministic claim checker treats as a claim, so prices live on the cards only.

    strip_claims(text, shown_items, user_text=...) -> StripResult
    PriceStripStream(shown_items, user_text=...)   feed()/finish() for the WS token stream

Switch: env ``PRICE_STRIP``. DEFAULT OFF. Only ``1``/``true``/``on``/``yes`` enable it; anything
else (unset, empty, ``0``, ``false``, junk) is off, and the value is read on every call. A
processor error fails closed to ``STRIP_FALLBACK`` (never to the unstripped text).

Decision per sentence, fail-closed (verifier round 3):

1. No claim: kept untouched.
2. Any size / stock / delivery / discount / percent claim: the WHOLE sentence is dropped (unless the
   claim sits inside a denial clause: "I do not have size data").
3. Only price figures (currency amounts, bare figures in price context, number words, "2k"):
   the sentence is CUT only when the cut is provably clean, otherwise dropped. Provably clean means
   the amount (with its currency and trailer) is a parenthetical on its own, or follows exactly
   "at" / "for" / "priced at" (aside or sentence opener), and nothing governs it: no
   not / never / no / than / under / over / between / from / to / was / now / reduced /
   cheaper ... within a few words. Anything else (verbs, ranges, comparisons, negations, lists)
   drops the sentence.
4. After a cut the result must be a well-formed clause (capital start, a verb if the original had
   one, no figure, no dangling preposition or copula, no debris such as ", is" or "- -");
   otherwise the sentence is dropped.
5. An emptied reply serves ``STRIP_FALLBACK``.

Not stripped: claims inside a denial clause, the shopper's own budget echoed back, the shopper's own
size request ("for an XL kurta"), figures that are part of a shown item's name, composition
("100% cotton"), and counts of things ("3 options").
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from src.agents.claim_checker import (
    _BUDGET_WORDS,
    _CUR,
    _CUR_SUFFIX,
    _RE_NUMWORDS,
    _UNIT_AFTER,
    _Claim,
    _clause_denials,
    _extract_claims,
    _in_denial,
    _is_id_like,
    _mentions,
    _money_claims,
    _name_number_exempt,
    _normalize_number_words,
    _sentences,
    _size_request_echo,
    _to_float,
)

logger = logging.getLogger(__name__)

PRICE_STRIP_ENV = "PRICE_STRIP"
_ON_VALUES = frozenset({"1", "true", "on", "yes"})
# Sent when the processor itself fails or nothing is left: no price, size, stock or delivery text.
STRIP_FALLBACK = "Here are the closest matches I found. Tap any item for details."
MAX_OPEN_SENTENCE_CHARS = 800  # same hard cap as the grounding stream (quadratic rescans)
# claim kinds removed by this arm (AMENDMENT 6 added delivery; stock covers availability wording)
_STRIP_KINDS = frozenset({"price", "percent", "discount", "size", "stock", "delivery"})


def price_strip_enabled() -> bool:
    """True only when PRICE_STRIP is 1/true/on/yes (default: off). Read on every call."""
    return os.environ.get(PRICE_STRIP_ENV, "").strip().lower() in _ON_VALUES


@dataclass(frozen=True)
class StripResult:
    """Outcome of stripping one reply."""

    text: str
    removed: list[str] = field(default_factory=list)  # the claim spans taken out
    dropped_sentences: int = 0
    replaced: bool = False  # nothing was left, or the processor failed: STRIP_FALLBACK served
    failed_closed: bool = False


# --------------------------------------------------------------------------- claim detection

_MAGNITUDE = r"(?:thousand|lakhs?|lacs?|crores?|hundred|grand)"
_MAGNITUDE_WORDS = frozenset("thousand lakh lakhs lac lacs crore crores hundred grand".split())
_TENS_TEENS = frozenset(
    "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty "
    "forty fifty sixty seventy eighty ninety".split()
)
_RE_DIGIT_MAGNITUDE = re.compile(rf"\b\d[\d,.]*(?:k\b|\s*{_MAGNITUDE}\b)", re.I)
_RE_A_GRAND = re.compile(
    r"\b(?:a|one|two|three|four|five|six|seven|eight|nine|ten)\s+grand\b", re.I
)
_RE_TYPO_AMOUNT = re.compile(r"\b\d[\d,]*[oO][oO\d,]*\s*(?:bucks|rupees?|rs|inr)\b", re.I)
_RE_LAST_PIECE = re.compile(
    r"\blast\s+(?:piece|pieces|one|unit|units|few|couple)\b|\bwhile\s+(?:stocks?|supplies)\s+last\b|"
    r"\bone\s+(?:piece|unit)\s+(?:left|remaining)\b",
    re.I,
)
# promo / finance wording the extractor has no pattern for: the whole sentence goes
_RE_PROMO = re.compile(
    r"\b(?:emi|mrp|promo|coupon|voucher|code\s+[A-Z0-9]{4,}|cash\s*back|reduced\s+to|marked\s+down|"
    r"price\s+(?:drop|cut)|no[\s\-]cost|instal+ments?|per\s+month|/\s*month)\b",
    re.I,
)
# any figure: digits in any script, with thousands separators (comma, dot, space, apostrophe)
_FIGURE = re.compile(
    r"(?<![\w.])\d+(?:[,.’'  ]\d+)*(?:\s?(?:k|lakhs?|lacs?|crores?|thousand|hundred)\b)?"
)
_COUNT_AFTER = re.compile(
    r"^\s*-?\s*(?:st|nd|rd|th|picks?|choices?|kurtas?|kurtis?|shirts?|dress(?:es)?|sarees?|looks?|"
    r"outfits?|options?|items?|pieces?|pcs|pairs?|sets?|colou?rs?|styles?|brands?|stores?|results?|"
    r"products?)\b",
    re.I,
)
# a NUMBER WORD run is price-like when it is a magnitude, a compound or a tens / teens word
_RE_PLAIN_COUNT = re.compile(r"\s*(?:%|percent\b|per\s*cent\b)", re.I)


def _widen(sent: str, c: _Claim) -> _Claim:
    """Grow a claim to cover every number-word run it touches.

    The checker finds claims on a same-length copy where "fifteen hundred" became "1500" plus
    padding, so a claim's span can cover only the first few letters of the words ("fift").
    """
    a, b = c.start, c.end
    runs = [m.span() for m in _RE_NUMWORDS.finditer(sent)]
    changed = True
    while changed:
        changed = False
        for ra, rb in runs:
            if ra < b and rb > a and (ra < a or rb > b):
                a, b = min(a, ra), max(b, rb)
                changed = True
    return c if (a, b) == (c.start, c.end) else _Claim(c.kind, a, b, c.value, c.flavour)


def _extra_claims(sent: str, found: list[_Claim]) -> list[_Claim]:
    """Forms the extractor misses entirely: "2 thousand", "a grand", "last piece", bare figures.

    Only added where no extractor claim overlaps, so a shopper's own echoed budget (found, then
    exempted) is never turned back into a claim here.
    """
    taken = [(c.start, c.end) for c in _extract_claims(sent)] + [(c.start, c.end) for c in found]
    extra: list[_Claim] = []

    def add(kind: str, m: re.Match[str], value: float | None = None) -> None:
        if not any(m.start() < e and m.end() > s for s, e in taken):
            extra.append(_Claim(kind, m.start(), m.end(), value))
            taken.append((m.start(), m.end()))

    for rx in (_RE_DIGIT_MAGNITUDE, _RE_A_GRAND, _RE_TYPO_AMOUNT):
        for m in rx.finditer(sent):
            add("price", m)
    for m in _RE_NUMWORDS.finditer(sent):
        after = sent[m.end() :]
        if _RE_PLAIN_COUNT.match(after) or _UNIT_AFTER.match(after):
            continue  # "fifty percent", "twelve options": a count, not money
        words = re.findall(r"[a-z]+", m.group(0).lower())
        magnitude = any(w in _MAGNITUDE_WORDS for w in words)
        compound = len([w for w in words if w not in {"a", "an", "and"}]) >= 2  # "nineteen ninety"
        if magnitude or compound or any(w in _TENS_TEENS for w in words):
            add("price", m)
    for m in _RE_LAST_PIECE.finditer(sent):
        add("stock", m)
    for m in _RE_PROMO.finditer(sent):
        add("discount", m)
    for m in _FIGURE.finditer(sent):  # every other figure: a price claim unless a count / id
        after = sent[m.end() :]
        digits = re.sub(r"\D", "", m.group(0))
        if (
            _COUNT_AFTER.match(after)
            or _UNIT_AFTER.match(after)
            or _RE_PLAIN_COUNT.match(after)
            or _is_id_like(m.group(0).replace(" ", ""))
            or len(digits) >= 7
        ):
            continue
        try:
            value: float | None = _to_float(m.group(0).replace(" ", " "), None)
        except ValueError:
            value = None
        add("price", m, value)
    return extra


def _claims_to_strip(
    sent: str,
    items: Sequence[dict[str, Any]],
    user_amounts: list[float],
    user_text: str,
) -> list[_Claim]:
    found = [c for c in _extract_claims(sent) if c.kind in _STRIP_KINDS]
    claims = found + _extra_claims(sent, found)
    if not claims:
        return []
    _, name_spans = _mentions(sent, list(items))
    clauses = _clause_denials(sent)
    out: list[_Claim] = []
    for c in claims:
        if c.kind == "percent" and c.flavour == "material":
            continue
        if _in_denial(clauses, c.start):
            continue
        if any(ns <= c.start and c.end <= ne for ns, ne in name_spans):
            continue  # part of a shown item's own name ("Levis 511", "Pack of 3", "Diwali Sale")
        if c.kind == "price":
            if _name_number_exempt(sent, c, items):
                continue
            head = sent[max(0, c.start - 40) : c.start]
            budget = bool(_BUDGET_WORDS.search(head[-30:])) or bool(
                re.match(
                    r"\s*(?:budget|range|limit|cap|ceiling|max|maximum)\b",
                    sent[c.end : c.end + 12],
                    re.I,
                )
            )
            if (
                budget
                and c.value is not None
                and any(abs(float(c.value) - u) <= 1.0 for u in user_amounts)
            ):
                continue  # the shopper's own number
        if (
            c.kind == "size"
            and c.flavour == ""
            and _size_request_echo(sent, c.start, c.end, str(c.value), user_text, name_spans)
        ):
            continue
        out.append(c)
    return [_widen(sent, c) for c in out]


# --------------------------------------------------------------------------- the cut

# words that govern a figure: a removed span next to one of them changes the meaning of what is
# left ("is not under ₹1,000" -> "is not"), so the whole sentence goes
_GOVERN = frozenset(
    "not never no nor longer more less cheaper cheapest cheap lower higher than under over above "
    "below between onwards onward from to till until upto was now reduced discounted off save "
    "saves saving extra additional per each minus plus within beyond exceeds exceed exceeding "
    "costs cost costing worth around about approximately roughly nearly almost just only".split()
)
# a verb / copula / modifier right before the cut would be left without its object
_BAD_PREV = frozenset(
    "is are was were be been being comes come sells sell selling goes go runs run starts start "
    "available priced listed sold stocked offered retails retail stands stand costs cost only just "
    "get gets got buy buys grab pay pays paying".split()
)
_LEAD_PAREN = re.compile(r"\(\s*(?:(?:priced\s+at|at|about|around|approx\.?)\s+)?$", re.I)
_LEAD_AT = re.compile(r"(?:,\s*)?\b(?:priced\s+at|priced|at|for)\s+$", re.I)
_TRAILER = re.compile(r"(?:\s*/[-=])?(?:\s+(?:only|each|apiece))?", re.I)
_DANGLING_END = re.compile(
    r"\b(?:and|or|but|with|for|at|in|of|to|the|a|an|is|are|was|were|while|which|from|under|over|"
    r"than|by|so|also|not|no|never)\s*[.!?…]*\s*$",
    re.I,
)
_VERBISH = re.compile(
    r"\b(?:is|are|was|were|has|have|had|offers?|gives?|pairs?|looks?|feels?|comes?|makes?|works?|"
    r"keeps?|brings?|adds?|suits?|features?|fits?|can|will|would|could|should|may|might|let|try|"
    r"pick|choose|consider|go|opt|get|add|check|see|show|ask|tell|need|want|like|love|help|stands?|"
    r"matches|match|create|creates|delivers?|balances?|flatters?|elevates?|complements?|grab|"
    r"[a-z]{3,}(?:ing|ed))\b",
    re.I,
)
_BAD_AFTER_COMMA = re.compile(
    r",\s*(?:is|are|was|were|pairs|looks|feels|has|have|comes|goes|gives|offers|makes|works)\b",
    re.I,
)
_DEBRIS = re.compile(
    r"\b(?:at|for|of|and|or|with|than)\s*[.,;:!?]|[,;]\s*[,;]|\(\s*\)|-\s+-|\|\s*\||\*|\s[,.;:!?]",
    re.I,
)
_NUM_FRAGMENT = re.compile(r"\b(?:een|teen|ety|ty)\b", re.I)
_CURRENCY_DIGIT = re.compile(
    r"(?:₹|\bRs\.?|\bINR\b|\bUSD\b|\$)\s*\d|\d[\d,]*\s*(?:rupees?|dollars?|/-|bucks)\b", re.I
)


def _words_near(text: str, start: int, end: int) -> set[str]:
    """Lowercase words in the 4 words before ``start`` and the 3 words after ``end``."""
    before = re.findall(r"[A-Za-z']+", text[max(0, start - 60) : start])[-4:]
    after = re.findall(r"[A-Za-z']+", text[end : end + 40])[:3]
    return {w.lower() for w in [*before, *after]}


def _amount_span(sent: str, c: _Claim) -> tuple[int, int]:
    """The claim grown over its currency symbol / suffix / trailer ("Rs. 1,299/- only")."""
    a, b = c.start, c.end
    left = re.search(rf"{_CUR}\s*$", sent[:a])
    if left:
        a = left.start()
    right = re.match(rf"(?:{_CUR_SUFFIX})*", sent[b:])
    b += right.end() if right else 0
    tr = _TRAILER.match(sent[b:])
    b += tr.end() if tr else 0
    star = re.match(r"\*+", sent[b:])
    b += star.end() if star else 0
    return a, b


def _clean_cut(
    sent: str, claims: list[_Claim], name_spans: Sequence[tuple[int, int]]
) -> str | None:
    """The sentence with every price figure cut out, or None when any cut is not provably clean."""
    spans: list[tuple[int, int]] = []
    for c in sorted(claims, key=lambda c: c.start):
        a, b = _amount_span(sent, c)
        if spans and a < spans[-1][1]:
            return None  # overlapping / adjacent amounts (ranges, "X to Y", lists)
        # (1) a parenthetical holding only the amount: "(₹1,499)", "(priced at ₹1,499)"
        pm = _LEAD_PAREN.search(sent[:a])
        if pm and re.match(r"\s*\)", sent[b:]):
            lo = pm.start()
            while lo > 0 and sent[lo - 1] == " ":
                lo -= 1
            hi = b + re.match(r"\s*\)", sent[b:]).end()  # type: ignore[union-attr]
            lo_gov, hi_gov = lo, hi
        else:
            lm = _LEAD_AT.search(sent[:a])
            if not lm:
                return None
            lo, hi = lm.start(), b
            opener = not sent[:lo].strip()
            if opener:
                if not re.match(r"\s*,", sent[b:]):
                    return None  # "At ₹999 the Blue Kurta ...": no clean seam
                hi = b + re.match(r"\s*,", sent[b:]).end()  # type: ignore[union-attr]
            elif lm.group(0).lstrip().startswith(",") and re.match(r"\s*,", sent[b:]):
                hi = b + re.match(r"\s*,", sent[b:]).end()  # type: ignore[union-attr]
                # ", priced at ₹9, is ...": the aside's closing comma goes with it
            lo_gov, hi_gov = lo, hi
        if _words_near(sent, lo_gov, hi_gov) & _GOVERN:
            return None
        before = re.findall(r"[A-Za-z']+", sent[:lo])
        if before and before[-1].lower() in _BAD_PREV:
            return None  # "sells at 1499 and ..." -> "sells and ...": the verb lost its object
        if sent[:lo].strip() and not any(
            ne <= lo and not sent[ne:lo].strip(" ,") for _, ne in name_spans
        ):
            return None  # only "<item name> at ₹X" is provably clean; "..., all for ₹X" is not
        spans.append((lo, hi))
    pieces: list[str] = []
    last = 0
    for lo, hi in spans:
        pieces.append(sent[last:lo])
        last = hi
    pieces.append(sent[last:])
    return "".join(pieces)


def _repair(text: str) -> str:
    """Tidy whitespace and punctuation after a clean cut."""
    t = re.sub(r"[ \t]+", " ", text)
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    t = re.sub(r"([,;])\s*(?=[,;.!?])", "", t)
    t = re.sub(r"^\s*[,;:]\s*", "", t)
    return t.strip()


def _well_formed(
    body: str,
    original: str,
    items: Sequence[dict[str, Any]],
    amounts: list[float],
    user_text: str,
) -> bool:
    """Post-cut guards: capital start, a verb, no figure, no dangling word, no debris."""
    if not body or not body[0].isalpha() and body[0] not in "\"'“":
        return False
    if body[0].isalpha() and not body[0].isupper():
        return False
    if len(re.findall(r"[A-Za-z]+", body)) < 3:
        return False
    if _VERBISH.search(original) and not _VERBISH.search(body):
        return False
    if _DANGLING_END.search(body) or _BAD_AFTER_COMMA.search(body) or _DEBRIS.search(body):
        return False
    if body.count("(") != body.count(")") or _NUM_FRAGMENT.search(body):
        return False
    if _CURRENCY_DIGIT.search(body):
        return False
    return not _claims_to_strip(body, items, amounts, user_text)


def _strip_sentence(
    sent: str, items: Sequence[dict[str, Any]], user_amounts: list[float], user_text: str
) -> tuple[str | None, list[str]]:
    """(cleaned sentence or None when it must go whole, the claim texts removed)."""
    claims = _claims_to_strip(sent, items, user_amounts, user_text)
    if not claims:
        return sent, []
    gone = [sent[c.start : c.end] for c in claims]
    if any(c.kind != "price" for c in claims):
        return None, gone  # size / stock / delivery / discount / percent: no clause to cut around
    cut = _clean_cut(sent, claims, _mentions(sent, list(items))[1])
    if cut is None:
        return None, gone
    lead_ws = sent[: len(sent) - len(sent.lstrip())]
    trail_ws = sent[len(sent.rstrip()) :]
    body = _repair(cut)
    if body and body[0].islower():
        body = body[0].upper() + body[1:]  # an opener ("At ₹999, the ...") was cut off
    end_punct = re.search(r"[.!?…]+(?=\s*$)", sent)
    if end_punct and body and not re.search(r"[.!?…]$", body):
        body += end_punct.group(0)
    if not _well_formed(body, sent, items, user_amounts, user_text):
        return None, gone  # fail closed: never emit a sentence the guards distrust
    return lead_ws + body + trail_ws, gone


# --------------------------------------------------------------------------- whole reply


def _user_amounts(user_text: str) -> list[float]:
    return [
        float(c.value)
        for c in _money_claims(_normalize_number_words(user_text or ""))
        if isinstance(c.value, float)
    ]


def strip_claims(
    text: str,
    shown_items: Sequence[dict[str, Any]],
    *,
    user_text: str = "",
    extra_amounts: Iterable[float] = (),
) -> StripResult:
    """Remove every price / discount / size / stock / delivery claim from free prose; fail closed.

    ``extra_amounts`` is accepted for signature parity with ``ground_reply`` and ignored: in this
    arm no money figure belongs in the text at all.
    """
    del extra_amounts
    if not text or not text.strip():
        return StripResult(text)
    try:
        items = list(shown_items)
        amounts = _user_amounts(user_text)
        parts: list[str] = []
        removed: list[str] = []
        dropped = 0
        last = 0
        for _, e in _sentences(text):
            # whitespace-only spans are filtered by _sentences: the gap goes with the next sentence
            cleaned, gone = _strip_sentence(text[last:e], items, amounts, user_text)
            last = e
            removed += gone
            if cleaned is None:
                dropped += 1
                continue
            parts.append(cleaned)
        out = "".join(parts) + (text[last:] if parts else "")
        if not out.strip():
            return StripResult(STRIP_FALLBACK, removed, dropped, replaced=True)
        # a removed first sentence leaves its successor's leading space behind
        return StripResult(out.lstrip() if dropped else out, removed, dropped)
    except Exception as exc:  # noqa: BLE001 - fail closed on ANY processor error
        logger.warning("[price_strip] processor error, serving fallback: %r", exc)
        return StripResult(STRIP_FALLBACK, replaced=True, failed_closed=True)


class PriceStripStream:
    """Sentence-at-a-time stripping of a token stream (the WS path).

    Raw chunks are buffered until a sentence is known to be complete (the next one has started or
    the stream ended), then stripped and emitted whole. Same 800-character cap as the grounding
    stream; past it the buffer is cut at the last whitespace and judged as a sentence.
    """

    def __init__(self, shown_items: Sequence[dict[str, Any]], *, user_text: str = "") -> None:
        self._items = list(shown_items)
        self._user_text = user_text
        self._amounts: list[float] = []
        self._raw = ""
        self._sent: list[str] = []
        self._outbox: list[str] = []
        self._seen_text = False
        self._dead = False
        self.removed: list[str] = []
        self.dropped_sentences = 0
        self.replaced = False
        self.failed_closed = False

    @property
    def text(self) -> str:
        """Everything emitted so far (what the user saw and what is persisted)."""
        return "".join(self._sent)

    def _emit(self, piece: str) -> None:
        if not self._sent and not piece.strip():
            return
        if not self._sent:
            piece = piece.lstrip()
        if piece:
            self._sent.append(piece)
            self._outbox.append(piece)

    def _judge(self, sentence: str) -> None:
        if not self._amounts:
            self._amounts = _user_amounts(self._user_text)
        cleaned, gone = _strip_sentence(sentence, self._items, self._amounts, self._user_text)
        self.removed += gone
        if cleaned is None:
            self.dropped_sentences += 1
        else:
            self._emit(cleaned)

    def _advance(self, final: bool) -> None:
        while self._raw.strip():
            spans = _sentences(self._raw)
            if len(spans) >= 2 or (final and spans):
                end = spans[0][1]
                sentence, self._raw = self._raw[:end], self._raw[end:]
                self._judge(sentence)
                continue
            break
        if len(self._raw) > MAX_OPEN_SENTENCE_CHARS:
            head = self._raw[:MAX_OPEN_SENTENCE_CHARS]
            spaces = [m.start() for m in re.finditer(r"\s", head)]
            cut = spaces[-1] if spaces else MAX_OPEN_SENTENCE_CHARS
            sentence, self._raw = self._raw[:cut], self._raw[cut:]
            self._judge(sentence)

    def feed(self, chunk: str) -> list[str]:
        """Add a raw chunk; return the pieces now safe to emit."""
        if self._dead or not chunk:
            return []
        if chunk.strip():
            self._seen_text = True
        try:
            self._raw += chunk
            self._advance(final=False)
        except Exception as exc:  # noqa: BLE001 - fail closed
            self._fail(exc)
        out, self._outbox = self._outbox, []
        return out

    def _fail(self, exc: Exception) -> None:
        logger.warning("[price_strip] stream processor error, emitting nothing more: %r", exc)
        self._dead = True
        self.failed_closed = True
        self._raw = ""

    def finish(self) -> list[str]:
        """End of stream: strip the last sentence; serve STRIP_FALLBACK when nothing was left."""
        if not self._dead:
            try:
                self._advance(final=True)
            except Exception as exc:  # noqa: BLE001
                self._fail(exc)
        if self._seen_text and (not self.text.strip() or self.failed_closed):
            self.replaced = True
            self._emit(("\n\n" if self.text.strip() else "") + STRIP_FALLBACK)
        out, self._outbox = self._outbox, []
        return out
