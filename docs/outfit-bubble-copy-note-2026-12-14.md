# Outfit turn: bubble text is only "**Outfit suggestion**" (open copy item, not a #148 regression)

Seen in the 2026-12-14 live check ("Sangeet outfit under ₹3,000": 9 cards, streamed text
`**Outfit suggestion**`). The bare bubble is not caused by grounded rendering (#148):

- `src/agents/graph.py` (outfit branch, ~line 3931) sets `answer = "**Outfit suggestion**"` plus
  empty-slot notes. #148 did not touch that branch. Per the Fix #13 code comment there (dated
  2026-07-16; commit ddb548b is a squash dated 2026-08-06) the rationale lives only in the
  `outfit_rationale` field (the "Stylist's note" box), to stop it printing twice.
- #148 did touch the rationale itself: `src/agents/outfit/rationale.py` (~line 516) runs
  `ground_reply` on each generated rationale (so the `outfit_rationale` field does go through
  grounding). `api/routes/chat.py` (~line 765) calls it only in the WS empty-reply retry path
  (`retry_text`), not on the general chat reply; the outfit bubble does not go through it.
- The pre-#148 live eval already shows the same bubble with grounding OFF:
  `reports/grounding_live_2026-12-05/off.json` (p07, outfit path) has `**Outfit suggestion**`
  followed by four "I don't have pricing information" lines
  (`docs/grounding-live-eval-2026-12-05.md` item 3). Those lines match the price fallback message
  in `src/agents/grounding.py` (~line 25, `_FALLBACK_MSGS["price"]`); which code path appended
  them to the bubble in that arm was not traced (unverified).
- Not verified: the 2026-12-14 Sangeet capture (`p1.json`/`p2.json`) did not record the final
  event, so whether `outfit_rationale` was populated in that live turn is unknown.

Open item (outfit copy, separate ticket): the bubble carries no sentence about the look. Decide
whether to add a one-line intro built from the cards, or keep the rationale box as the only copy.

Gate checker: the repo claim checker already treats "I don't have delivery or stock details for X"
as no claim when `user_text` is passed (as `scripts/grounding_live_analyze.py` does); the
over-flagging regex was in a throwaway live-gate script, not in the repo. Pinned by
`test_checker_disclaimer_is_not_a_claim_but_a_delivery_promise_is`.
