# Outfit turn: bubble text is only "**Outfit suggestion**" (open copy item, not a #148 regression)

Seen in the 2026-12-14 live check ("Sangeet outfit under ₹3,000": 9 cards, streamed text
`**Outfit suggestion**`). It is not caused by grounded rendering (#148):

- `src/agents/graph.py` (outfit branch, ~line 3931) sets `answer = "**Outfit suggestion**"` plus
  empty-slot notes. Since Fix #13 (commit ddb548b, 2026-07-16) the rationale lives only in the
  `outfit_rationale` field (the "Stylist's note" box), to stop it printing twice.
- #148 did not touch that branch: `ground_reply` runs on the chat-respond path only, and
  `api/routes/chat.py` passes `outfit_rationale` through untouched.
- The pre-#148 live eval already shows the same text with grounding OFF:
  `reports/grounding_live_2026-12-05/off.json` (p07, outfit path) has `**Outfit suggestion**`
  followed by four "I don't have pricing information" lines; see
  `docs/grounding-live-eval-2026-12-05.md` item 3.

Open item (outfit copy, separate ticket): the bubble carries no sentence about the look. Decide
whether to add a one-line intro built from the cards, or keep the rationale box as the only copy.
Gate checker: the claim checker already treats "I don't have delivery or stock details for X" as
no claim when `user_text` is passed (as `scripts/grounding_live_analyze.py` does); the
over-flagging regex was in a throwaway live-gate script, not in the repo.
