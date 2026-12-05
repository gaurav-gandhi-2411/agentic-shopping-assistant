"""Hamper requests: a PRODUCT DECISION (architect 2026-12-04, docs/fashion-allowlist.md Amendment 2).

StyleMaitri shows clothing, footwear and jewellery. A query that explicitly asks for a hamper or gift
hamper gets NO hampers (the fashion allowlist excludes them from every result) and a fixed notice
saying so, instead of an unrelated look. Deterministic detector, fixed text, no LLM call: the chat
routes (REST and WebSocket) answer such a turn without invoking the agent.
"""

from __future__ import annotations

import re
from typing import Any

# Why a plain word match: "hamper" has no apparel sense, so any mention is a hamper request
# ("diwali gift hamper", "bridal hamper box", "hampers for rakhi"). Gift cards, sets and boxes are
# left to the normal path (they are excluded by the allowlist, but the user is not told a notice).
_HAMPER_RE = re.compile(r"\bhampers?\b", re.IGNORECASE)

HAMPER_NOTICE = (
    "StyleMaitri shows clothing, footwear and jewellery, so I can't show hampers or gift sets. "
    "Tell me the occasion and who it is for, and I will suggest an outfit, shoes or jewellery."
)


def is_hamper_request(message: object) -> bool:
    """True when the user's message explicitly asks for a hamper / gift hamper."""
    return isinstance(message, str) and _HAMPER_RE.search(message) is not None


def hamper_result(state: dict[str, Any]) -> dict[str, Any]:
    """The agent-shaped result for a hamper turn: notice text, no cards, session context kept."""
    messages = list(state.get("messages") or [])
    return {
        **state,
        "final_answer": HAMPER_NOTICE,
        "messages": messages + [{"role": "assistant", "content": HAMPER_NOTICE}],
        "tool_calls": [],
        "current_plan": None,
        "new_items_this_turn": False,
        "out_of_catalogue": False,
    }
