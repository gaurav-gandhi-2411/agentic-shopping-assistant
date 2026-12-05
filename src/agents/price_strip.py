"""Price-strip post-processor: free prose with every price / discount / size / stock claim removed.

The third arm of the PR #148 re-run (docs/grounding-v5-acceptance.md, AMENDMENT 5). It is
independent of grounded rendering: the reply is the model's own prose (``GROUNDED_RENDERING=0``
behaviour) and this module removes whatever the deterministic claim checker would treat as a
price, discount, size or availability claim, so prices live on the cards only.

    strip_claims(text, shown_items, user_text=...) -> StripResult
    PriceStripStream(shown_items, user_text=...)   feed()/finish() for the WS token stream

Switch: env ``PRICE_STRIP``. DEFAULT OFF. Only ``1``/``true``/``on``/``yes`` enable it; anything
else (unset, empty, ``0``, ``false``, junk) is off, and the value is read on every call, so an
operator turns it off by unsetting it or setting ``0``. A processor error fails closed to
``STRIP_FALLBACK`` (never to the unstripped text).

Granularity: only the claim and its lead-in ("priced at", "at", "for", "is available in") go; the
rest of the sentence stays, with dangling punctuation / conjunctions repaired. A sentence goes
whole only when nothing grammatical is left (the claim was its predicate: "It is in stock.").

Not stripped: claims inside a denial clause ("I don't have size data"), the shopper's own budget
echoed back ("under ₹2000" when they typed 2000), the shopper's own size request ("for an XL
kurta"), words that are part of a shown item's own name, and delivery / shipping language (not in
the registered scope; the checker still reports it).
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
    _RE_NUMWORDS,
    _UNIT_AFTER,
    _Claim,
    _clause_denials,
    _extract_claims,
    _in_denial,
    _mentions,
    _money_claims,
    _name_number_exempt,
    _normalize_number_words,
    _sentences,
    _size_request_echo,
)
from src.agents.grounded_names import short_name

logger = logging.getLogger(__name__)

PRICE_STRIP_ENV = "PRICE_STRIP"
_ON_VALUES = frozenset({"1", "true", "on", "yes"})
# Sent when the processor itself fails: carries no price, size or stock statement.
STRIP_FALLBACK = "Here are the closest matches I found. Tap any item for details."
MAX_OPEN_SENTENCE_CHARS = 800  # same hard cap as the grounding stream (quadratic rescans)
# claim kinds in scope: price, percent (non-material), discount, size, stock. Not delivery.
_STRIP_KINDS = frozenset({"price", "percent", "discount", "size", "stock"})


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


# --------------------------------------------------------------------------- phrase expansion

_COPULA = r"(?:is|are|was|were|be|being)"
# words that introduce a claim and go with it ("priced at", "for", "in", "only", ...)
_LEAD_WORDS = (
    r"(?:is|are|was|were|be|comes?|costs?|costing|priced?|pricing|listed|available|sold|retails?|"
    r"starts?|starting|going|goes|sells?|selling|retailing|only|just|about|around|approximately|"
    r"approx|roughly|"
    r"at|for|in|of|from|under|below|over|above|upto|up\s+to|within|less\s+than|more\s+than|"
    r"between|worth|a\s+mere|merely|now|currently|size|sizes|stocked|stock|left|each|all|both|"
    r"flat|extra|additional|get|enjoy|save|saves|saving|grab|snag|score|exactly|also|even|still|"
    r"already|really|very|further|another|"
    r"cheapest|lowest|low|best|same|special|regular|full|original|sale|discounted|final|"
    r"total|price|prices|cost|rate|offer|offered|deal)"
)
# "a flat 20% off", "the same price": an article belongs to the lead-in only before these words
_ADJ_AFTER_ARTICLE = (
    r"(?:flat|extra|additional|special|cheapest|lowest|low|best|same|regular|full|original|final|"
    r"total|mere|merely|price|prices|cost|rate|deal|offer|sale|discounted)"
)
# a comma / "and" / "but" in front of the lead-in goes with it (", priced at ₹1,399,")
_LEAD_RE = re.compile(
    rf"(?:[,;]\s*(?:(?:and|but|while|which)\s+)?|\b(?:and|but)\s+)?"
    rf"(?:\b(?:(?:a|an|the)\s+(?={_ADJ_AFTER_ARTICLE}\b)|{_LEAD_WORDS})\b\s*)+$",
    re.I,
)
_VERB_LEADS = frozenset(
    "is are was were be comes come costs cost costing priced price pricing listed available sold "
    "retails retail starts start starting going goes sells sell selling retailing stocked "
    "offered".split()
)
_TRAIL_RE = re.compile(
    r"^(?:\s*/-|\s+(?:only|each|apiece|respectively|now|today|right\s+now|currently|"
    r"per\s+(?:piece|item|pair)|or\s+so|range|bracket|on\s+sale|at\s+the\s+moment)\b)+",
    re.I,
)
_GLUE_GAP = re.compile(r"^\s*(?:,|/|&|and|or|to|-|–|—|\+|vs\.?|respectively)?\s*$", re.I)
_DANGLING_END = re.compile(
    r"(?:\s+(?:and|or|but|with|for|at|in|of|to|the|a|an|is|are|was|were|while|which|from|"
    r"under|over|than|by|so|also))+\s*(?=[.!?…]*$)",
    re.I,
)
_DANGLING_BEFORE_COMMA = re.compile(
    r"\s+(?:and|or|but|with|for|at|in|of|to|the|a|an|than|by|on|as|about|around)\s*(?=[,;:])", re.I
)
# a lowercase first word after a cut means a clause was cut off its subject: drop the sentence
_FRAGMENT_START = frozenset(
    "on for at with when if and but so which whichever what where that or of in to from by than "
    "as while is are was were be off selling sold priced costing costs cost going goes worth each "
    "apiece only just also then though although because since unless until yet nor per whether "
    "retails retailing".split()
)
# debris a cut can leave: a preposition / "and" with nothing after it, empty list slots
_DEBRIS = re.compile(r"\b(?:at|for|of|and|or|with|than)\s*[.,;:!?]|[,;]\s*[,;]|\(\s*\)", re.I)
# a number-word fragment left by a cut that missed part of a run ("fift|een hundred")
_NUM_FRAGMENT = re.compile(r"\b(?:een|teen|ety|ty)\b", re.I)
_CURRENCY_DIGIT = re.compile(
    r"(?:₹|\bRs\.?|\bINR\b|\bUSD\b|\$)\s*\d|\d[\d,]*\s*(?:rupees?|/-|bucks)\b", re.I
)
# claims the checker's extractor does not see but this arm must remove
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
_IMPERATIVES = frozenset(
    "pick try grab check see get add go consider choose opt let ask tell show enjoy pair match "
    "take wear style mix browse explore".split()
)
_CLAUSE_STARTS = _IMPERATIVES | frozenset(
    "you it the this these those that here there we they he she i a an both all each our your "
    "its their my one some most many either neither any every".split()
)
_NEW_SUBJECT = re.compile(
    r"(?i:(?:the|a|an|this|that|these|those|my|our|your|his|her|its|their|both|each|all|it|they|"
    r"he|she|we|you|i)\b)|[A-Z]"
)
_VERBISH = re.compile(
    r"\b(?:is|are|was|were|has|have|had|offers?|gives?|pairs?|looks?|feels?|comes?|makes?|works?|"
    r"keeps?|brings?|adds?|suits?|features?|fits?|can|will|would|could|should|may|might|let|try|"
    r"pick|choose|consider|go|opt|get|add|check|see|show|ask|tell|need|want|like|love|help|stands?|"
    r"matches|match|create|creates|delivers?|balances?|flatters?|elevates?|complements?|"
    r"[a-z]{3,}(?:ing|ed))\b",
    re.I,
)


@dataclass
class _Cut:
    start: int
    end: int
    verb_lead: bool = False  # the lead-in held a finite verb ("is available in")
    lead: str = ""  # the lead-in text that was swallowed
    lead_comma: bool = False  # the lead-in opened with ", " (an aside: "x, priced at ₹9, y")
    keep: str = ""  # text put back where the cut was ("are " in "are under ₹2,000 and perfect")
    drop_sentence: bool = False  # "comes in at ₹999 and perfect": nothing sensible to keep


def _enclosing_paren(s: str, a: int, b: int) -> tuple[int, int] | None:
    """Span of the innermost (...) around [a, b), or None."""
    lo = s.rfind("(", 0, a)
    if lo == -1 or s.find(")", lo, a) != -1:
        return None
    hi = s.find(")", b)
    if hi == -1 or s.find("(", b, hi) != -1:
        return None
    return lo, hi + 1


def _expand(s: str, a: int, b: int) -> _Cut:
    """Grow a claim span to its lead-in / trailer; a whole short parenthetical goes as one."""
    cur = re.search(rf"{_CUR}\s*$", s[:a])  # the second bound of a range has no symbol of its own
    if cur:
        a = cur.start()
    par = _enclosing_paren(s, a, b)
    if par:
        inner = s[par[0] + 1 : par[1] - 1]
        rest = inner[: a - par[0] - 1] + inner[b - par[0] - 1 :]
        if len(re.findall(r"[A-Za-z]{2,}", rest)) <= 3:
            lo = par[0]
            while lo > 0 and s[lo - 1] == " ":
                lo -= 1
            return _Cut(lo, par[1])
    t = _TRAIL_RE.match(s[b:])
    end = b + (t.end() if t else 0)
    m = _LEAD_RE.search(s[:a])
    cut = _Cut(a, end)
    if m:
        cut.start = m.start()
        lead_words = re.findall(r"[a-z]+", m.group(0).lower())
        cut.verb_lead = any(w in _VERB_LEADS for w in lead_words)
        cut.lead_comma = bool(re.match(r"[,;]", m.group(0)))
        cut.lead = m.group(0)
    return cut


def _join_following_clause(s: str, cut: _Cut) -> None:
    """A verb lead-in followed by "and/but ...": decide what the second clause hangs on.

    "comes in at ₹1,499 and looks great" -> the second verb becomes the main one;
    "are under ₹2,000 and perfect"       -> keep the copula: "are perfect";
    anything else                        -> no sensible sentence is left, drop it.
    """
    conj = re.match(r"\s*(?:and|but|while|which)\b\s*", s[cut.end :], re.I)
    if not (cut.verb_lead and conj):
        return
    cut.end += conj.end()
    rest = s[cut.end :]
    if _VERBISH.match(rest):
        return
    if _NEW_SUBJECT.match(rest):
        # "The Blue Kurta is ₹1,649 and the Brown Kurta is ₹1,449": keeping the copula would
        # splice two noun phrases ("The Blue Kurta is the Brown Kurta"); there is no clause left
        cut.drop_sentence = True
        return
    cop = re.search(rf"\b{_COPULA}\b", cut.lead, re.I)
    if cop:
        cut.keep = f"{cop.group(0)} "
    else:
        cut.drop_sentence = True


# --------------------------------------------------------------------------- one sentence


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
        if c.kind != "price" and any(ns <= c.start and c.end <= ne for ns, ne in name_spans):
            continue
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


def _widen(sent: str, c: _Claim) -> _Claim:
    """Grow a claim to cover every number-word run it touches.

    The checker finds claims on a same-length copy where "fifteen hundred" became "1500" plus
    padding, so a claim's span can cover only the first few letters of the words ("fift"); cutting
    that left "een hundred" behind. The span is therefore widened to whole runs here.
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
    """Price / stock forms the extractor misses entirely ("2 thousand", "a grand", "last piece").

    Only added where no extractor claim overlaps, so a shopper's own echoed budget (found, then
    exempted) is never turned back into a claim here.
    """
    taken = [(c.start, c.end) for c in _extract_claims(sent)] + [(c.start, c.end) for c in found]
    extra: list[_Claim] = []

    def add(kind: str, m: re.Match[str]) -> None:
        if not any(m.start() < e and m.end() > s for s, e in taken):
            extra.append(_Claim(kind, m.start(), m.end(), None))
            taken.append((m.start(), m.end()))

    for rx in (_RE_DIGIT_MAGNITUDE, _RE_A_GRAND, _RE_TYPO_AMOUNT):
        for m in rx.finditer(sent):
            add("price", m)
    for m in _RE_NUMWORDS.finditer(sent):
        after = sent[m.end() :]
        if re.match(r"\s*(?:%|percent\b|per\s*cent\b)", after, re.I) or _UNIT_AFTER.match(after):
            continue  # "fifty percent", "twelve options": a count, not money
        words = re.findall(r"[a-z]+", m.group(0).lower())
        magnitude = any(w in _MAGNITUDE_WORDS for w in words)
        compound = len([w for w in words if w not in {"a", "an", "and"}]) >= 2  # "nineteen ninety"
        if magnitude or compound or any(w in _TENS_TEENS for w in words):
            add("price", m)
    for m in _RE_LAST_PIECE.finditer(sent):
        add("stock", m)
    return extra


def _residue(
    body: str, items: Sequence[dict[str, Any]], amounts: list[float], user_text: str
) -> bool:
    """True when a claim, a number-word fragment or a currency figure is still in ``body``.

    The fail-closed check after a cut: anything left means the cut rules missed something, and the
    caller drops the sentence rather than emitting it. Figures that overlap a claim the extractor
    saw but exempted (the shopper's own budget, a denial) are legitimate and ignored.
    """
    if _claims_to_strip(body, items, amounts, user_text):
        return True
    if _NUM_FRAGMENT.search(body):
        return True
    seen = [(c.start, c.end) for c in _extract_claims(body)]
    return any(
        not any(m.start() < e and m.end() > s for s, e in seen)
        for m in _CURRENCY_DIGIT.finditer(body)
    )


def _merge(s: str, cuts: list[_Cut]) -> list[_Cut]:
    """Sort cuts and merge those that overlap or touch across a glue word ("₹999 and ₹1,299")."""
    cuts = sorted(cuts, key=lambda c: (c.start, c.end))
    merged: list[_Cut] = []
    for c in cuts:
        if merged and (c.start <= merged[-1].end or _GLUE_GAP.match(s[merged[-1].end : c.start])):
            last = merged[-1]
            last.end = max(last.end, c.end)
            last.verb_lead = last.verb_lead or c.verb_lead
            last.lead = last.lead or c.lead
        else:
            merged.append(c)
    return merged


def _repair(text: str) -> str:
    """Fix the punctuation / conjunction debris a cut leaves behind."""
    t = re.sub(r"\s+", " ", text)
    for _ in range(3):
        t = re.sub(r"\(\s*\)", "", t)
        t = re.sub(r"\s+([,.;:!?])", r"\1", t)
        t = re.sub(r"([,;:])\s*(?=[,;:.!?])", "", t)  # ", ," ", ." "; ."
        t = re.sub(r"\s*[—–-]+\s*(?=[,.;:!?]|$)", "", t)  # a dash with nothing after it
        t = re.sub(r"^\s*[,;:]\s*", "", t)
        t = _DANGLING_BEFORE_COMMA.sub("", t)
        t = _DANGLING_END.sub("", t)
        t = re.sub(r"\s+", " ", t).strip()
    return t


def _strip_sentence(
    sent: str, items: Sequence[dict[str, Any]], user_amounts: list[float], user_text: str
) -> tuple[str | None, list[str]]:
    """(cleaned sentence or None when nothing grammatical is left, removed claim texts)."""
    claims = _claims_to_strip(sent, items, user_amounts, user_text)
    if not claims:
        return sent, []
    gone = [sent[c.start : c.end] for c in claims]
    if any(c.kind == "discount" for c in claims):
        # "a bargain", "on sale", "a great deal": a bare promo word has no clause to cut around
        return None, gone
    cuts = _merge(sent, [_expand(sent, c.start, c.end) for c in claims])
    for c in cuts:
        _join_following_clause(sent, c)
    pieces: list[str] = []
    last = 0
    verb_cut = False
    for c in cuts:
        if c.drop_sentence or (
            c.verb_lead
            and not c.lead_comma
            and sent[: c.start].strip()
            and re.match(r"\s*[,;]", sent[c.end :])
        ):
            return None, gone  # the claim was the main predicate and a clause is left hanging
        pieces += [sent[last : c.start], c.keep]
        last = c.end
        verb_cut = verb_cut or (c.verb_lead and not c.keep)
    pieces.append(sent[last:])
    lead_ws = sent[: len(sent) - len(sent.lstrip())]
    trail_ws = sent[len(sent.rstrip()) :]
    body = _repair("".join(pieces))
    words = re.findall(r"[A-Za-z]+", body)
    if len(words) < 3:
        return None, gone
    if body[0].islower() and body.split(" ", 1)[0].lower() in _FRAGMENT_START:
        return None, gone
    if verb_cut and not _VERBISH.search(body):
        return None, gone  # the claim was the predicate
    if cuts[0].start <= len(lead_ws) and body[0].islower():
        first = re.match(r"[a-z']+", body)
        if not first or first.group(0) not in _CLAUSE_STARTS:
            # "A grand gets you a kurta" -> "gets you a kurta": the cut took the subject. Only a
            # pronoun / determiner / imperative can open what is left of an introductory phrase.
            return None, gone
    if body[0].islower():
        body = body[0].upper() + body[1:]
    end_punct = re.search(r"[.!?…]+(?=\s*$)", sent)
    if end_punct and not re.search(r"[.!?…]$", body):
        body += end_punct.group(0)
    if _grammar_broken(body, items) or _residue(body, items, user_amounts, user_text):
        return None, gone  # fail closed: never emit a sentence the guards distrust
    return lead_ws + body + trail_ws, gone


def _grammar_broken(body: str, items: Sequence[dict[str, Any]]) -> bool:
    """Post-cut guard: debris, a leading fragment, or two noun phrases spliced across a cut."""
    if _DEBRIS.search(body):
        return True
    first = re.match(r"[A-Za-z']+", body)
    if first and first.group(0).lower() in _FRAGMENT_START and re.match(r"[A-Za-z']+\s*,", body):
        return True  # "Selling, the Blue Kurta ..." / "Priced, ..."
    if first and first.group(0).lower() in {"is", "are", "was", "were", "off"}:
        return True  # "Is what the Blue Kurta costs." / "Off the Blue Kurta, great."
    names = [re.escape(n) for n in (short_name(i) for i in items) if len(n) > 1]
    return bool(
        names
        and re.search(
            rf"\b(?:is|are|was|were|costs?)\s+(?:the\s+|a\s+|an\s+)?(?:{'|'.join(names)})\b",
            body,
            re.I,
        )
    )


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
    """Remove every price / discount / size / stock claim from free prose; fail closed.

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
