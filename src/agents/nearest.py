"""The options nearest above a budget, when nothing fits it (evals/budget/ACCEPTANCE.md, condition 4)."""

from __future__ import annotations

from collections.abc import Callable

_BANDS = (1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 40.0)


def nearest_above(search: Callable[[dict[str, float]], list[dict]], cap: float, want: int) -> list[dict]:
    """Matching products that cost more than ``cap``, cheapest first.

    ``search`` takes a price filter. A search returns the best matches of its price band, not the cheapest, so the
    band starts just above the budget and widens until ``want`` products are found. What a narrow band found stays:
    a wide one is full of expensive products again.
    """
    found: dict[str, dict] = {}
    for high in [*(cap * f for f in _BANDS), None]:
        band = {"price_min": cap} if high is None else {"price_min": cap, "price_max": high}
        for it in search(band):
            if (it.get("price_inr") or 0) > cap:
                found.setdefault(str(it["article_id"]), it)
        if len(found) >= want:
            break
    return sorted(found.values(), key=lambda it: it["price_inr"])


def over_budget_reply(items: list[dict], cap: float, *, look: bool = False) -> str:
    """The reply when nothing fits. It only speaks of what was found and of the cards it comes with: a product the
    search missed, or one piece of a look, may still cost less."""
    first = f"I couldn't put together a look within ₹{cap:,.0f}." if look else f"I found nothing within ₹{cap:,.0f} for this."
    return (
        f"{first} These are the nearest options I found, and they are over budget: "
        f"from ₹{min(it['price_inr'] for it in items):,.0f}."
    )
