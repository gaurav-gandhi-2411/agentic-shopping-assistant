"""The last check before cards leave the server: with a budget, no card may cost more, unless it says so.

evals/budget/ACCEPTANCE.md, condition 3. The steps before this one already respect the budget. This one does not
rely on them: it reads the budget from the message itself and the price from the catalogue.
"""

from __future__ import annotations

import json
import logging
import math
import weakref
from collections.abc import Callable
from typing import Any

import pandas as pd

from src.agents.budget_parser import parse_budget

logger = logging.getLogger(__name__)

PriceOf = Callable[[str], float | None]
_CARD_LISTS = ("retrieved_items", "more_options", "partner_retrieved_items", "partner_complements")

_prices: tuple[weakref.ref[pd.DataFrame], dict[str, float]] | None = None


def catalogue_prices(catalogue: pd.DataFrame) -> PriceOf:
    """Price by article id in this catalogue (kept until another catalogue is loaded)."""
    global _prices
    if _prices is None or _prices[0]() is not catalogue:
        pairs = zip(catalogue["article_id"].astype(str), catalogue["price_inr"], strict=True)
        _prices = weakref.ref(catalogue), {a: float(p) for a, p in pairs if p is not None and not math.isnan(p)}
    return _prices[1].get


def apply_budget_guard(result: dict[str, Any], message: str, price_of: PriceOf) -> dict[str, Any]:
    """``result`` without the cards above the budget. ``result`` itself when the turn has no budget or no new cards.

    The budget is the one stated in ``message``, else the one the step carried over (``budget_cap_inr``). A card above
    it stays only with the "over budget" label: an option shown because nothing fits, or a product the shopper chose.
    """
    cap = parse_budget(message) or result.get("budget_cap_inr")
    if not cap or not result.get("new_items_this_turn"):
        return result
    comparing = any("compare" in call for call in result.get("tool_calls") or [])
    removed: list[str] = []

    def check(card: dict[str, Any] | None) -> dict[str, Any] | None:
        if card is None or card.get("_owned"):
            return card
        price = price_of(str(card.get("article_id")))
        # Each card carries the budget, so that "More like this" on the page keeps it.
        if price is not None and price <= cap:
            card = {**card, "_budget_inr": cap}
            return {**card, "price_inr": price, "_over_budget": False} if card.get("_over_budget") else card
        if price is not None and (card.get("_over_budget") or card.get("_chosen") or comparing):
            return {**card, "price_inr": price, "_budget_inr": cap, "_over_budget": True}
        removed.append(str(card.get("article_id")))
        return None

    def check_all(cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [kept for c in cards if (kept := check(c)) is not None]

    out = dict(result)
    for key in _CARD_LISTS:
        if out.get(key):
            out[key] = check_all(out[key])
    out["partner_seed_item"] = check(out.get("partner_seed_item"))
    if out.get("outfit_variants"):
        looks = [
            {**v, "seed_item": check(v.get("seed_item")), "complements": check_all(v.get("complements") or [])}
            for v in out["outfit_variants"]
        ]
        out["outfit_variants"] = [v for v in looks if v["seed_item"] or v["complements"]]
    if removed:
        logger.warning(json.dumps({"event": "budget_guard_removed", "budget": cap, "article_ids": sorted(set(removed))}))
    return out
