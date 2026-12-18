"""Grounding by construction for LLM reply text (V5).

The LLM refers to catalogue items only by id (``[item:ID]``, ``[price:ID]``); this module renders
names and prices from the catalogue record, then removes any sentence that still carries a price /
size / stock / discount / delivery claim the shown records do not back, or that references an id
outside the shown set. Validation fails closed: on any error, or when nothing survives, the free
text is replaced by a template sentence built from the records.

    ground_reply(text, shown_items, user_text=..., fallback=...) -> GroundResult

Pure and deterministic (no I/O, no LLM). Kill switch: env ``GROUNDED_RENDERING`` set to
``0``/``false``/``off``/``no`` disables every caller; it is read on each call.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from src.agents.claim_checker import Violation, _extract_claims, _mentions, _sentences, check
from src.agents.grounded_names import (
    collapse_repeats,
    glued_rival_fragment,
    name_parts,
    rival_fits_typed_better,
    short_name,
    strip_connector_echo,
    strip_head_repeat,
    strip_tail_repeat,
    typed_phrase_names_item,
)
from src.agents.grounding import grounded_fallback_reply

logger = logging.getLogger(__name__)

# private-use characters that bracket a price rendered from a [price:ID] token (id-bound)
_MARK_OPEN = ""
_MARK_CLOSE = ""

KILL_SWITCH_ENV = "GROUNDED_RENDERING"
_OFF_VALUES = frozenset({"0", "false", "off", "no"})

# [item:123] / [price:123]; the id charset is deliberately loose so a malformed or invented id is
# still recognised as a token (and then rejected as unknown) instead of leaking into the text.
_TOKEN_RE = re.compile(r"\[\s*(?P<kind>[A-Za-z_]+)\s*:\s*(?P<id>[^\]\s]{1,80})\s*\]")
_STRAY_RE = re.compile(r"\[\s*(?:item|price)\s*:", re.IGNORECASE)
_NON_PRICE_KINDS = frozenset({"size", "stock", "percent", "discount", "delivery"})

RESPOND_ID_RULES = """\
REFERRING TO ITEMS (this overrides any instruction above about naming items or quoting prices):
- Each item below has an id. Refer to an item ONLY by writing [item:ID] with its id, for example \
"the [item:123] is a great pick". Do not type an item's name yourself.
- To mention an item's price write [price:ID], for example "[item:123] at [price:123]". Never \
type a price, size, stock level, discount, offer or delivery detail yourself; the app fills in \
names and prices from the catalogue.
- Only use ids from the list below."""


def grounded_rendering_enabled() -> bool:
    """False when the operator set GROUNDED_RENDERING to 0/false/off/no (default: enabled)."""
    return os.environ.get(KILL_SWITCH_ENV, "1").strip().lower() not in _OFF_VALUES


def add_id_rules(prompt: str) -> str:
    """Insert the id-reference rules just before the prompt's closing instruction."""
    marker = "Write your response now."
    if marker in prompt:
        return prompt.replace(marker, RESPOND_ID_RULES + "\n\n" + marker)
    return prompt + "\n\n" + RESPOND_ID_RULES


@dataclass(frozen=True)
class GroundResult:
    """Outcome of grounding one reply."""

    text: str
    flags: list[str] = field(default_factory=list)
    replaced: bool = False  # the whole text was swapped for the template sentence
    failed_closed: bool = False  # ... because validation itself raised


def _record_name(item: dict[str, Any]) -> str:
    """The name shown in a sentence: the catalogue title without store suffix / colour tag."""
    return short_name(item)


def _record_price(item: dict[str, Any]) -> str | None:
    price = item.get("price_inr")
    if isinstance(price, bool) or not isinstance(price, (int, float)) or price <= 0:
        return None
    return f"₹{price:,.0f}"


# a price the model typed itself right after the token ("(₹1,449)", "for Rs 999", "is ₹2,999"):
# the checker judges it; appending the catalogue price as well would print two
_TYPED_PRICE = re.compile(
    r"\s*(?:\(\s*|[:,—-]*\s*(?:(?:at|for|is|are|was|costs?|priced|only|just|@)\s+){0,2})"
    r"(?:₹|Rs\.?|INR)\s*\d",
    re.I,
)


# "at" / "for" left dangling in front of a price once a repeated item name is dropped
_BARE_CONNECTOR = re.compile(r"^\s*(?:at|for|@)\s*$")
# "₹1,078 and ₹1,078 respectively" (two id-bound prices that came out equal) -> "₹1,078 each"
_EQUAL_PRICES = re.compile(
    rf"({_MARK_OPEN}(₹[\d,]+){_MARK_CLOSE})\s+and\s+{_MARK_OPEN}\2{_MARK_CLOSE}\s+respectively"
)


def _price_binding_ok(toks: Sequence[re.Match[str]], ctx: Sequence[str], flags: list[str]) -> bool:
    """Bind every ``[price:K]`` to an ITEM ID, never to name text; False on any mismatch.

    Rules, in order: (1) a list of items and a list of prices on opposite sides of each other in
    the same id order ("[item:1] and [item:2] cost [price:1] and [price:2] respectively") bind by
    position; (2) otherwise the token right before the price must be its ``[item:K]`` (or, for a
    price that opens the sentence, the token right after it); a price that follows another price,
    or an unrelated token, cannot be bound and is rejected; (3) with no item token in the sentence
    it binds to the items of the previous sentence that had some (``ctx``); (4) with nothing to
    bind to it is a descriptive reference and is left to the claim checker. K != J is a wrong-item
    price whatever the two items are called (identical or nested names included).
    """
    items = [(m.start(), m.group("id")) for m in toks if m.group("kind").lower() == "item"]
    prices = [(m.start(), m.group("id")) for m in toks if m.group("kind").lower() == "price"]
    if not prices:
        return True
    ids = [i for _, i in items]
    if (
        items
        and len(prices) == len(items)
        and [p for _, p in prices] == ids
        and (
            max(s for s, _ in items) < min(s for s, _ in prices)
            or max(s for s, _ in prices) < min(s for s, _ in items)
        )
    ):
        return True
    for idx, m in enumerate(toks):
        if m.group("kind").lower() != "price":
            continue
        pid = m.group("id")
        prev = toks[idx - 1] if idx > 0 else None
        nxt = toks[idx + 1] if idx + 1 < len(toks) else None
        if not items:  # nothing named in this sentence: the last named items, else descriptive
            bound = set(ctx)
            if not bound:
                continue
        elif prev is not None and prev.group("kind").lower() == "item":
            bound = {prev.group("id")}  # "[item:J] at [price:K]": adjacent token = the binding
        elif prev is None and nxt is not None and nxt.group("kind").lower() == "item":
            bound = {nxt.group("id")}  # "[price:K] for [item:J]"
        else:
            bound = set()  # a price after another price / after nothing adjacent: unbindable
        if pid not in bound:
            flags.append(f"price_wrong_item:{pid}")
            return False
    return True


def _display_name(item: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> tuple[str, str]:
    """(rendered name, colour tag still to be recognised as typed text).

    Two shown items with the same short name get a distinguishing detail (their colour tag, else
    their store) so the rendered text identifies the item, not just the price.
    """
    name, tag = name_parts(item)
    me = str(item.get("article_id"))
    twins = [
        o for oid, o in by_id.items() if oid != me and short_name(o).casefold() == name.casefold()
    ]
    if not twins:
        return name, tag
    if tag and all(name_parts(o)[1].casefold() != tag.casefold() for o in twins):
        return f"{name} – {tag}", tag  # only a tag the twins do not share tells them apart
    raw = str(item.get("display_name") or item.get("prod_name") or "")
    segs = [s.strip() for s in raw.split(" | ")]
    store = segs[1] if len(segs) > 1 and segs[1] and not segs[1].startswith("(") else ""
    store = re.sub(r"\s*\([^()]*\)\s*$", "", store)
    return (f"{name} – {store}" if store else name), tag


def _types_another_items_name(
    before: str, name: str, item_id: str, by_id: dict[str, dict[str, Any]]
) -> bool:
    """True when the words right before a token are the short name of ANOTHER item.

    Two or more words match case-insensitively; a one-word name ("Kurta") only as a Title-Case
    word, so ordinary prose ("the kurta") before a token is not mistaken for a name.
    """
    for other_id, other in by_id.items():
        other_name = short_name(other)
        if other_id == item_id or other_name == name:
            continue
        pattern = r"\W+".join(re.escape(w) for w in other_name.split())
        flag = "(?i)" if len(other_name.split()) >= 2 else ""
        if re.search(rf"{flag}\b{pattern}\W*$", before):
            return True
    return False


def _render_sentence(
    sentence: str,
    by_id: dict[str, dict[str, Any]],
    flags: list[str],
    *,
    enrich: bool = True,
    ctx: list[str] | None = None,
    exempt: list[tuple[int, int]] | None = None,
) -> str | None:
    """Substitute tokens in one sentence; None when the sentence must be dropped.

    ``enrich`` (the default; the token-mode stream turns it off because it must stay a prefix of
    what was already sent) adds two things around ``[item:ID]``: a typed copy of the name or of
    its colour tag next to the token is removed (never a doubled name), and the catalogue price is
    appended as "Name (₹1,078)" unless the sentence already carries ``[price:ID]`` for that item.
    """
    toks = list(_TOKEN_RE.finditer(sentence))
    segs = [sentence[: toks[0].start()] if toks else sentence]
    segs += [
        sentence[m.end() : toks[i + 1].start() if i + 1 < len(toks) else len(sentence)]
        for i, m in enumerate(toks)
    ]
    priced = {m.group("id") for m in toks if m.group("kind").lower() == "price"}
    bad = False
    last_named = ""  # id of the item named most recently in this sentence
    prev_ids = list(ctx) if ctx is not None else []
    known = [m for m in toks if m.group("id") in by_id]
    if not _price_binding_ok(known, prev_ids, flags):
        bad = True  # a price bound to a different item than the one it follows
    if ctx is not None:
        item_ids = [m.group("id") for m in toks if m.group("kind").lower() == "item"]
        if item_ids:
            ctx[:] = item_ids  # kept or not: a later bare [price:K] must match what was last named
    out = ""
    for i, m in enumerate(toks):
        out += segs[i]
        kind = m.group("kind").lower()
        item = by_id.get(m.group("id"))
        deduped = False
        if item is None:
            flags.append(f"unknown_id:{m.group('id')}")
            bad = True
            continue
        if kind == "item":
            rendered = _record_name(item)
            nxt = toks[i + 1] if i + 1 < len(toks) else None
            if (
                rendered
                and enrich
                and last_named == m.group("id")
                and nxt is not None
                and nxt.group("kind").lower() == "price"
                and nxt.group("id") == m.group("id")
            ):
                # named already in this sentence, now "just [item:A] at [price:A]": price only
                segs[i + 1] = _BARE_CONNECTOR.sub("", segs[i + 1])  # "just ₹787", not "at ₹787"
                continue
            if rendered and enrich:
                name, tag = _display_name(item, by_id)
                before_strip = out
                out = strip_tail_repeat(out, name, tag)
                deduped = out == before_strip and typed_phrase_names_item(
                    segs[i], item, [o for k, o in by_id.items() if k != m.group("id")]
                )
                others = [o for k, o in by_id.items() if k != m.group("id")]
                if out == before_strip:
                    # "<full name> – the [item:A]": the name is typed, only a dash/article sits
                    # between it and the token; keep the typed copy, drop connector + token name
                    echo = strip_connector_echo(out, name, others)
                    if echo is not None:
                        out, deduped = echo, True
                if rival_fits_typed_better(segs[i], item, others) or glued_rival_fragment(
                    strip_tail_repeat(segs[i], name, tag), item, others
                ):
                    flags.append(f"name_mismatch:{m.group('id')}")
                    bad = True  # the typed words are another item's name: never pair them
                last_named = m.group("id")
                # what is left of the typed text once a copy of THIS item's name is removed
                leftover = strip_tail_repeat(segs[i], name, tag)
                if _types_another_items_name(leftover, short_name(item), m.group("id"), by_id):
                    flags.append(f"name_mismatch:{m.group('id')}")
                    bad = True  # "<name of X> [item:Y]" would print two names: fail closed
                segs[i + 1] = strip_head_repeat(segs[i + 1], name, tag)
                price = _record_price(item)
                typed_price = bool(_TYPED_PRICE.match(segs[i + 1]))  # "[item] (₹1,449)", "for ₹9"
                if price and m.group("id") not in priced and not typed_price:
                    # the price is bound to this very id, so the checker must not re-judge it
                    # against name text (marked here, unmarked at the end of the sentence)
                    rendered = f"{name} {_MARK_OPEN}({price}){_MARK_CLOSE}"
                    priced.add(m.group("id"))  # one price per item per sentence
                if deduped:
                    # the typed words already name it: keep them, add at most the price
                    out = out.rstrip(" ,")
                    tail = rendered[len(name) :].strip()
                    rendered = (" " + tail) if tail else ""
                    if not tail and segs[i + 1][:1].isalnum():
                        rendered = " "
        elif kind == "price":
            price_text = _record_price(item) or ""
            rendered = f"{_MARK_OPEN}{price_text}{_MARK_CLOSE}" if price_text else ""
        else:
            flags.append(f"unsupported_token:{kind}")
            bad = True
            continue
        if not rendered and not deduped:
            flags.append(f"no_record_value:{kind}:{m.group('id')}")
            bad = True
        out += rendered
    out += segs[-1]
    if enrich:
        out = collapse_repeats(out)
        out = _EQUAL_PRICES.sub(
            # a third price in front ("₹700, ₹500 and ₹500 respectively") keeps the full list
            lambda mt: (
                mt.group(0)
                if mt.string[: mt.start()].rstrip().endswith(",")
                else f"{mt.group(1)} each"
            ),
            out,
        )
    if not bad and _STRAY_RE.search(out):
        flags.append("stray_token")
        bad = True
    clean, bound = _unmark(out)
    if exempt is not None:
        exempt.extend(bound)
    return None if bad else clean


def _unmark(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Remove the id-bound price markers; returns the clean text and the spans they covered."""
    clean: list[str] = []
    spans: list[tuple[int, int]] = []
    start = n = 0
    for ch in text:
        if ch == _MARK_OPEN:
            start = n
        elif ch == _MARK_CLOSE:
            spans.append((start, n))
        else:
            clean.append(ch)
            n += 1
    return "".join(clean), spans


def _drop_bound(
    violations: Sequence[Violation], exempt: Sequence[tuple[int, int]]
) -> list[Violation]:
    """Drop price findings inside spans whose price token was id-bound by the render step.

    ``check`` attributes a price to the nearest mention BY NAME, which is wrong for a list
    ("A and B cost [price:A] and [price:B] respectively") and weak for identical or nested names;
    the render step already bound every token price to its item id and rejected mismatches.
    Typed prices are never exempt.
    """
    return [
        v
        for v in violations
        if not (
            v.kind in {"price", "price_wrong_item"}
            and any(s <= v.start and v.end <= e for s, e in exempt)
        )
    ]


def ground_reply(
    text: str,
    shown_items: Sequence[dict[str, Any]],
    *,
    user_text: str = "",
    extra_amounts: Iterable[float] = (),
    fallback: str | None = None,
) -> GroundResult:
    """Render id tokens from the records, strip unbacked claims, fail closed.

    Args:
        text: raw LLM text, possibly containing ``[item:ID]`` / ``[price:ID]`` tokens.
        shown_items: the item records the reply may talk about (ids = ``article_id``).
        user_text: the user's message; only used by the checker's budget / denial echo exemptions.
        extra_amounts: code-computed money figures rendered alongside the reply.
        fallback: template sentence used when nothing survives or validation raises; defaults to
            ``grounded_fallback_reply(shown_items)``.
    """
    if not text or not text.strip():
        return GroundResult(text)
    flags: list[str] = []
    try:
        by_id = {
            str(it.get("article_id")): it for it in shown_items if it.get("article_id") is not None
        }
        spans = _sentences(text)
        ctx: list[str] = []  # item ids of the last sentence that named some (binds bare prices)
        sent_exempt: list[list[tuple[int, int]]] = []
        rendered: list[str | None] = []
        for s, e in spans:
            ex: list[tuple[int, int]] = []
            rendered.append(_render_sentence(text[s:e], by_id, flags, ctx=ctx, exempt=ex))
            sent_exempt.append(ex)
        keep = [r is not None for r in rendered]

        kept_text = "".join(r for r in rendered if r is not None)
        offsets: list[tuple[int, int, int]] = []  # (start, end, span index) in kept_text
        exempt_spans: list[tuple[int, int]] = []  # id-bound token prices, in kept_text coordinates
        pos = 0
        for i, r in enumerate(rendered):
            if r is not None:
                offsets.append((pos, pos + len(r), i))
                exempt_spans += [(pos + a, pos + b) for a, b in sent_exempt[i]]
                pos += len(r)
        for v in _drop_bound(
            check(kept_text, shown_items, user_text=user_text, extra_amounts=extra_amounts),
            exempt_spans,
        ):
            flags.append(f"claim:{v.kind}")
            for start, end, i in offsets:
                if start <= v.start < end or start < v.end <= end:
                    keep[i] = False

        _drop_unattributed(rendered, keep, shown_items, user_text, extra_amounts, flags)

        if all(keep):
            # nothing dropped: the original text (gaps between sentences kept) with each sentence
            # rendered
            parts: list[str] = []
            last = 0
            for (s, e), r in zip(spans, rendered):
                parts += [text[last:s], r or ""]
                last = e
            return GroundResult("".join(parts) + text[last:], flags)
        survivors = "".join(r for r, k in zip(rendered, keep) if k and r is not None).strip()
        if survivors:
            return GroundResult(survivors, flags)
        return GroundResult(
            fallback if fallback is not None else grounded_fallback_reply(list(shown_items)),
            [*flags, "all_dropped"],
            replaced=True,
        )
    except Exception as exc:  # noqa: BLE001 - fail closed on ANY validator error
        logger.warning("[grounding] validator error, serving template: %r", exc)
        return GroundResult(
            fallback if fallback is not None else grounded_fallback_reply(list(shown_items)),
            [*flags, "validator_error"],
            replaced=True,
            failed_closed=True,
        )


def _drop_unattributed(
    rendered: list[str | None],
    keep: list[bool],
    items: Sequence[dict[str, Any]],
    user_text: str,
    extra_amounts: Iterable[float],
    flags: list[str],
) -> None:
    """Tighten sentences that make a claim without naming an item ("It is in stock in size M.").

    check() judges a sentence that names no item against the WHOLE shown set, so one item backing
    the claim would excuse it for all. Here such a sentence is judged against the items of the
    nearest preceding sentence that named some (the usual "It ..." follow-up); with no such
    sentence it must hold for EVERY shown item on the non-price kinds (size / stock / discount /
    delivery). Mutates ``keep`` in place.
    """
    extras = list(extra_amounts)
    prev_scope: list[dict[str, Any]] = []
    for i, sent in enumerate(rendered):
        if sent is None or not keep[i]:
            continue
        groups, _ = _mentions(sent, list(items))
        named = [it for _, its in groups for it in its]
        if named:
            prev_scope = named
            continue
        kinds = {c.kind for c in _extract_claims(sent)}
        if not kinds:
            continue
        if prev_scope:
            bad = [v for v in check(sent, prev_scope, user_text=user_text, extra_amounts=extras)]
        else:
            bad = [
                v
                for it in items
                for v in check(sent, [it], user_text=user_text, extra_amounts=extras)
                if v.kind in _NON_PRICE_KINDS
            ]
        if bad:
            keep[i] = False
            flags.append(f"unattributed_claim:{bad[0].kind}")
