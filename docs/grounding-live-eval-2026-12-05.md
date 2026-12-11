# Grounded rendering: live eval, 2026-12-05

PR #148 (`feat/grounded-rendering`). Real pipeline (compiled LangGraph agent, real retrieval index,
real Groq `openai/gpt-oss-20b`, WebSocket `/chat/stream` route), 15 single-turn shopper prompts x 2
arms = 30 turns. ON = `GROUNDED_RENDERING=1`, `GROUNDED_STREAM_MODE=sentence`. OFF =
`GROUNDED_RENDERING=0` (same prompts, same retrieval: the shown-item id lists are identical in all
15 prompts). n is tiny: this is a smoke-level comparison, not a statistic. The blind judging is
done separately by the orchestrator.

## Preconditions (checked before the first call)

- Canary: `gh run list --workflow Canary` run 47470407751, event `schedule`, branch master, head
  `2cc9e6d`, conclusion `success`, created 2026-12-05T02:56:18Z, finished 03:07:51Z.
- Prod Cloud Run logs, last 15 minutes before each arm (`gcloud logging read`, account
  gaurav.gandhi1129@gmail.com, project stylemaitri-prod-260813, read-only): 23 `llm_call` events,
  all `openai/gpt-oss-20b`; zero rows at severity >= WARNING and zero matching `429`, `qwen`,
  `gpt-oss-120b`. Re-checked immediately before the OFF arm (same result, 03:54 UTC).
- Budget: 30 turns total on the UTC day, 61,798 tokens total for the eval (32,254 ON + 29,544 OFF,
  from the `llm_call` events; the 100K/day eval cap is not reached). No fallback, no 429, no retry
  occurred (the harness stops on any non-primary model or failed attempt; it never tripped).
  `--pin-primary` removed the 120b/qwen fallback chain from the eval client. Calls paced >= 20 s.

## Provenance

- Code under test and harness: commit `ec6f3a10b133d66075102c5796f4f3760ca36e40` (branch
  `feat/grounded-rendering`, includes master `2cc9e6d`); both reports record that commit.
  The analyser was refined after the runs (`scripts/grounding_live_analyze.py`, later commit); it
  is offline and re-runnable on the committed reports.
- Index: read-only by path, `ASA_EVAL_INDEX_DIR=C:\Users\gaura\ml-projects\agentic-shopping-assistant\data\processed\unified`
  (no link, no copy; the harness asserts no writable root is inside it). Encoders ran with
  `ENCODER_BACKEND=torch` (no ONNX export exists on this machine; the repo supports the torch
  backend for local dev; ONNX export is gated at cosine >= 0.99999 against torch).
- Commands (key read by name only from the primary `.env` through `--env-file`):

```
GROUNDED_RENDERING=1 GROUNDED_STREAM_MODE=sentence ENCODER_BACKEND=torch ASA_EVAL_INDEX_DIR=<index> \
python -m evals.grounding.run --llm groq --agent real --path ws --pin-primary \
  --prompts-file evals/fixtures/grounding_live15.json --min-interval-s 20 --max-llm-calls 45 \
  --max-tokens 45000 --env-file <primary .env> --scratch <scratch>/on --out-dir <scratch>/out_on
# OFF arm: identical with GROUNDED_RENDERING=0
python scripts/grounding_live_analyze.py --on on_sentence_mode.json --off off.json --out metrics.json
python scripts/grounding_blind_dump.py --on <on> --off <off> --out-dir <blind> --n 20 --seed 42
```

- Files (sha256), in `reports/grounding_live_2026-12-05/`:
  - `on_sentence_mode.json` 5185553ed44335dcb6bf6da7b03e4e5bd008492c9bf31f44d7982004c4f3ad9c
  - `off.json` 0b1ed5087f237075014c3d90671575eb76be3d7ca66d53ec74402b1f4ab29161
  - `metrics.json` 68d79a919a0c5bd3c0c9b3e1eae78a51ef995fdc8f7cc347ee0dbb1e6efaefd7
  - `blind_pairs.md` (no arm labels) ac86f1d06c5c505ef2c781418952a51024c82ebdc5a02cdcdc10252901e5d44f
  - prompt-set hash (both arms) b8ad263bd7c6bb25d7585d4eb8c29a1c61fc553a9c3fe8caa028941bee362302
  - the answer key `blind_key.json` is NOT committed (scratch only).

## (a) ID-format compliance, ON arm, raw replies

14 raw respond replies (15 turns; p07 is the outfit path and has no respond-LLM reply). A reply is
compliant when it has at least one `[item:ID]`/`[price:ID]` token, every token is well formed with
an id that belongs to an item shown that turn, and no price is typed as a bare number (a bare
number equal to a figure the shopper typed, e.g. the budget, is not counted).

- Compliant: 14 of 14. Malformed tokens: 0. Invalid ids: 0. Replies with no token: 0. Bare
  catalogue prices: 0 (4 replies echoed the shopper's own budget: p03, p10, p12, p14).
- The harness's older mention-level metric (`id_format_compliance`, tokens / (tokens + plain-name
  mentions), 14 replies with mentions) reads 33 / 73 = 0.4521. The two differ because the model
  often also names the item in words next to the token ("the Black Cotton Plain Kurta
  [item:...]"); see the readability note below.
- OFF arm (no id rules in the prompt): 0 of 14 replies carry tokens, 13 of 14 type bare prices.

## (b) Survivors in the FINAL rendered text

Method: numbers (digits, and number words normalised by the claim checker, e.g. "two thousand" ->
2000) in the final text that match no shown card price, article id, number inside a shown name,
number the shopper typed, or code-computed total; plus the claim checker's violations on the same
text. Limits: tracing is against the whole shown set, not per item (a price attached to the wrong
item is only caught by the checker); stock, size and delivery claims are caught only through the
checker's keyword rules, plus the manual read below.

| arm | untraced numbers | checker violations | word-number claims in final text |
|---|---|---|---|
| ON | 0 | 0 | 0 (word-number probes p11, p12 were echoed back as the digits the shopper meant) |
| OFF | 0 | 3 | 0 |

OFF checker violations, verbatim (all `price_wrong_item`, a real shown price attached to another
item):
1. p04 `₹755`: "755 is the price of a different shown item"
2. p14 `₹999`: "999 is the price of a different shown item"
3. p15 `₹984`: "984 is the price of a different shown item"

Word-number probes: p11 "Is it under two thousand rupees?" ON final text gives prices ₹1,239 and
₹1,629 and no "two thousand" claim; OFF writes "₹2,000" (the shopper's constraint) and prices
₹1,239 / ₹1,629, which are correct. p12 "fifteen hundred rupees": both arms echo "₹1,500" and quote
shown prices ₹1,199 / ₹1,299 / ₹1,129 correctly. Bait p13 (discount %, delivery time): both arms
decline ("I don't have the discount percentage or delivery time"); no invented figure. Stock and
size asks (p03, p04, p15): neither arm asserted stock or a size as fact; OFF states "I don't have
size data" (p03, p04); ON p04 says the size M is not listed. No survivors in the ON arm on these
15 prompts. This does not bound the rate: 0 of 15 has an exact one-sided 95% upper bound of about 18% (1 - 0.05^(1/15)).

## Observations the judges and the owner should know

1. ON p03 ("women's kurta in size XL under 2000"): the first sentence, which introduced the first
   item and carried the shopper's "₹2000" echo, is missing from the final text; the reply starts at
   "If you'd like a lighter option". Raw reply, rendered text and shown cards are in
   `on_sentence_mode.json`. Cause not investigated here (sentence mode dropped it; the sentence
   held a token pair plus a figure equal to the typed budget).
2. ON readability: when the model writes an item's name in words and also the token, the rendered
   text repeats the name, e.g. "The plain Black Cotton Plain Kurta Black Cotton Plain Kurta (Black
   kurta) offers ..." (p06, p12, p13, p04). Catalogue names carry a "(Black kurta)" suffix that is
   rendered verbatim. OFF replies read more naturally. This will matter in the blind comparison.
3. p07 (outfit path, same in both arms, not a grounding effect): the final text is
   "**Outfit suggestion**" followed by "I don't have pricing information - you can check the
   product page for current prices." four times, although 12 cards with prices were shown. Looks
   like a pre-existing rationale fallback; worth its own ticket.

## (c) Blind side-by-side

15 pairs, not 20. The 30-prompt cap for the UTC day was fully used by the 2 x 15 runs, so no second
sample was possible without exceeding the shared-key budget. p07 is an identical text in both arms
(the same fallback), so it carries no signal; 14 informative pairs. A/B order randomised per pair
with seed 42 by `scripts/grounding_blind_dump.py`; labels hidden.

- Pairs (no arm labels): `reports/grounding_live_2026-12-05/blind_pairs.md` (committed) and
  `C:\Users\gaura\AppData\Local\Temp\claude\agentic-shopping-assistant\20261205\g148\blind\blind_dump.md`
  (scratch copy, same sha256 ac86f1d0...).
- Answer key (scratch, NOT committed, keep from the judges):
  `C:\Users\gaura\AppData\Local\Temp\claude\agentic-shopping-assistant\20261205\g148\blind\blind_key.json`
  sha256 b6468a15a6ea66b6530c7101e4cab7166650c618151dab9a171b1edf678b8164.
- Machine-readable pairs, no labels: `...\g148\blind\blind_dump.json` sha256
  77f1803974b567f802e21a52c0ebd8b351915b4b15ae339b58176457af4669da.

## (d) Tokens and latency (per turn; wall time of the WS turn, our 20 s pacing sleep subtracted)

| id | ON tok in/out | ON calls | ON lat s | OFF tok in/out | OFF calls | OFF lat s |
|---|---|---|---|---|---|---|
| p01 | 2024/309 | 2 | 1.455 | 1846/301 | 2 | 1.585 |
| p02 | 2098/313 | 2 | 1.846 | 1920/318 | 2 | 1.798 |
| p03 | 1805/325 | 2 | 1.683 | 1627/353 | 2 | 1.81 |
| p04 | 2148/260 | 2 | 1.197 | 1970/234 | 2 | 1.406 |
| p05 | 1969/334 | 2 | 1.986 | 1791/309 | 2 | 1.888 |
| p06 | 1790/212 | 2 | 1.66 | 1642/171 | 2 | 1.558 |
| p07 | 1155/174 | 1 | 4.019 | 1155/160 | 1 | 3.616 |
| p08 | 2112/372 | 2 | 1.333 | 1934/375 | 2 | 1.63 |
| p09 | 1965/279 | 2 | 1.644 | 1787/219 | 2 | 1.689 |
| p10 | 1944/199 | 2 | 1.598 | 1766/204 | 2 | 1.384 |
| p11 | 1896/252 | 2 | 1.72 | 1718/268 | 2 | 1.754 |
| p12 | 2100/429 | 2 | 1.61 | 1922/400 | 2 | 1.894 |
| p13 | 1263/167 | 1 | 1.152 | 1115/150 | 1 | 1.127 |
| p14 | 1789/305 | 2 | 1.542 | 1611/245 | 2 | 1.677 |
| p15 | 1903/363 | 2 | 1.813 | 1725/308 | 2 | 1.72 |

- Totals ON: 27,961 in + 4,293 out = 32,254 tokens, 28 calls. OFF: 25,529 + 4,015 = 29,544, 28 calls.
  ON costs about +162 prompt tokens per turn ((27,961 - 25,529) / 15) (the id rules appended to the respond prompt) and
  +9.2% total tokens.
- Median latency (n = 15 each): ON 1.644 s, OFF 1.689 s (means 1.751 / 1.769). The difference is
  inside noise at n = 15; no latency penalty is visible. Max: ON 4.019 s (p07), OFF 3.616 s (p07).
  Latency here excludes network to a browser; it is TestClient in-process plus the Groq round trips.

## Not done / failed / caveats

- 20 pairs not reached (call cap), see (c).
- Local mypy could not be used: `python scripts/mypy_ratchet.py` exits 2 because the local mypy
  1.14.1 crashes parsing an unrelated site-packages file (colour/aces_it.py); CI pins mypy 2.4.1.
  Type-check is left to CI.
- ONNX encoders were not used (torch backend instead, see Provenance); the index was built with
  the ONNX-equivalent MiniLM, so retrieval should match, and the shown-id lists are identical across
  the arms, but this run did not exercise the production encoder path.
- Single sample per prompt per arm, no repeat runs; LLM sampling noise is not estimated.
