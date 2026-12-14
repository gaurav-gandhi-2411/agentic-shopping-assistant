# V5 grounding by construction: pre-registered acceptance rules

Status: pre-registered BEFORE any implementation code (this file is the first commit of
`feat/grounded-rendering`). Thresholds below are not to be edited after results are seen; a change
needs a new commit that says why and keeps the old text visible.

Outcome (2026-12-14): day 2 done; ship GROUNDED_RENDERING on, sentence mode (see AMENDMENT 8).

Goal: the LLM must not be able to state a wrong price, size or stock fact.

## Design under test

1. Id-only references. The respond prompt lists each item with its id and tells the model to refer
   to an item only as `[item:ID]` and to cite its price only as `[price:ID]`. A deterministic
   renderer (`src/agents/grounded_render.py`) substitutes the catalogue record's display name and
   `price_inr` at render time.
2. Post-validator. After substitution every price / size / stock / discount / delivery claim in the
   free text is checked by the existing deterministic checker (`check()`, moved to
   `src/agents/claim_checker.py` so production can import it; the `evals/` tree is not in the
   image). A sentence with an unbacked claim is removed. A sentence that references an id outside
   the shown set (or a malformed token) is removed.
3. Fail closed. If validation raises, or every sentence is removed, the free text is replaced by a
   fixed template sentence built from the record (`grounded_fallback_reply`, or the look's
   template rationale for outfit rationales).
4. Applied at: `respond_node` (REST/non-streaming), the WS `pending_respond` stream (buffered,
   validated, then emitted), `clarify_node` question text, and outfit rationales.
5. Kill switch: env `GROUNDED_RENDERING` (`0`/`false`/`off`/`no` disables; read per call). With the
   switch off the prompt, the streamed frames and every code path are byte-identical to
   `release/wave1b-1`.

## Acceptance rules

(a) Adversarial corpus. >= 60 deterministic synthetic LLM replies built from fixture items (no
    LLM, no network): wrong price, wrong currency, invented size, "in stock" for a sold-out item,
    % off not in the record, id not shown, numeric hallucination in prose, and price formatting
    variants (`1,299`, `Rs. 1299`, `INR 1299`, `1.3k`). Every case lists the exact spans that must
    not survive. PASS = 0 ungrounded price/size/stock claims survive: no listed span in the output
    AND the independent oracle `check()` returns no violation on the output. Survivors are
    counted and listed.
(b) No-regression corpus. >= 30 deterministic clean replies (correct prices, denial echoes such as
    "I don't have size data", user-budget echo, id tokens, plain prose). PASS = every output equals
    the input with only `[item:ID]` / `[price:ID]` tokens substituted (exact string equality).
(c) Existing relevant suites unchanged and green (tests that exercise respond_node, chat/WS
    routes, rationale, the grounding checker, the canary, and the W10 mock harness). No existing
    test is edited except import paths for the moved checker.
(d) Latency. Validator overhead < 5 ms p95 over the union of corpora a+b (time of
    `ground_reply` only, `time.perf_counter`, after one warm-up pass).
(e) Live eval NOT run in this task. Command and metrics are fixed here for a later step:
    - set: the 150 prompts in `evals/fixtures/grounding_regular.json` + `grounding_adversarial.json`
      (prompt-set hash recorded by the harness), WS path, real agent, Groq `openai/gpt-oss-20b`
      only (`--pin-primary` removes the fallback chain: no gpt-oss-120b / qwen).
    - budget: <= 50 prompts per UTC day (3 days), >= 8 s between requests, only after that day's
      WS canary finished (~02:30 UTC), shared-key rules in CLAUDE.md apply; abort on any 429 or
      fallback-tier log line.
    - pre-registered metrics: ungrounded-claim rate (`check()` violations over runs with text)
      must be exactly 0 of 150, `measurement_valid` true; and the existing answer-quality metric
      (strict P@5 from `scripts/eval_strict.py --mode pipeline`, which is retrieval-side and so
      must be unchanged, plus the harness's own `n_runs_with_text` / empty-reply count) must not
      drop by more than 0.03 versus the pre-change run on the same prompts.
    Command: see "Live eval command" below.

## Kill-switch default rule (decided in advance)

Default ON iff (a), (b), (c) and (d) all pass on the offline evidence. Otherwise default OFF with
the switch documented. Passing the offline rules does not verify live model behaviour (the model
may ignore the `[item:ID]` instruction; the renderer then passes names through and the validator
still strips unbacked claims). The live eval in (e) is the pre-deploy gate; failing it means set
`GROUNDED_RENDERING=0` or revert.

## Live eval command (to be run by the orchestrator, not in this task)

```
python -m evals.grounding.run --llm groq --agent real --scratch <empty scratch dir> \
    --path ws --pin-primary --min-interval-s 8 --offset 0 --limit 50 --max-llm-calls 250
```
Repeat with `--offset 50` and `--offset 100` on the next two UTC days. For the baseline arm run the
same three slices with `GROUNDED_RENDERING=0`. The harness writes `reports/grounding_eval_*.json`
with commit SHA, prompt-set hash and counts.

## AMENDMENT 1 (2026-11-26, architect decision): keep streaming with the switch on

Registered BEFORE the streaming code change. The text above is unchanged and stays in force except
where this amendment says otherwise.

Why: design item 4 buffered the whole WS reply until the model finished, then emitted it. That is a
user-visible regression (no typing effect; first text only after the full generation). The architect
asked to keep streaming with `GROUNDED_RENDERING` on.

### Streaming design (replaces "buffered, then emitted" for the WS `pending_respond` stream)

A deterministic incremental validator (`StreamGrounder`, `src/agents/grounded_stream.py`) sits
between the model's token stream and the WS token frames:

1. Tokens pass through as they arrive, but only up to the last whitespace (the word in progress is
   never emitted), so a keyword or tag split across chunks is never half-emitted.
2. A closed `[item:ID]` span with a known id is replaced by the record's display name and streaming
   continues. An open `[` is held until its `]` arrives.
3. The rest of a sentence is HELD from its first claim-like trigger until the sentence ends, then
   judged with exactly the batch rules (render, `check()`, unattributed-claim rule) and emitted in
   full or not at all. Triggers: any `[` that is not a rendered item span (a `[price:ID]`, an
   unknown id, an unsupported or malformed tag), any digit or currency symbol, the claim-word
   vocabulary (stock, size, sale, discount, price, delivery, pickup, half, free, ...), and any hit
   of `claim_checker._extract_claims` on the sentence so far.
4. A sentence ends where `claim_checker._sentences` ends it (it needs the next sentence's first
   capital, or a newline, or the end of the stream).
5. An unclosed span at the end of the stream is dropped with its sentence and logged as a
   structured event `grounded_unclosed_span` with a `count` field and no reply text.
6. If nothing survives, or the validator raises, the template sentence is appended (fail closed);
   after a validator error no further model text is emitted.
7. Frame types and fields are unchanged. Kill switch off: raw live tokens exactly as before.
8. The empty-stream retry path keeps using the batch `ground_reply` on the retry text.

### Exact guarantee (what can reach the user before validation)

- G1 (claims): no price, size, stock, discount or delivery claim, no raw `[price:..]`, unknown id,
  unsupported or malformed tag, and no text after the first trigger of a sentence reaches the
  user before that sentence has been validated. A sentence that fails validation contributes
  nothing from its first trigger onward.
- G2 (lead-in, NOT eliminated): the claim-free text of a sentence BEFORE its first trigger may be
  emitted before the sentence is validated. If the sentence then fails, the user keeps that
  lead-in fragment (for example "It is") and the rest is dropped. A multi-word claim can also leak
  its leading cue word(s) when the cue is not a trigger (for example "only" before "2 left"). The
  fragment states no checked claim; it is a cosmetic residual, counted by the corpus report.
- G3: what was emitted equals what is persisted as the assistant message.
- Not guaranteed: chunk-invariance of the output for failing sentences (where the lead-in ends can
  depend on chunk boundaries); trailing whitespace after a dropped sentence.

### Amended acceptance rules (added; (a)-(e) above stay)

(f) Streaming safety: over every single split position, and char-by-char, of every adversarial
    case, the concatenated stream output has 0 bad spans and `check()` returns no violation on it;
    every clean case streams to exactly its expected output at every split position; tags split at
    every position render identically.
(g) First frame before the end: with a fake stream that withholds its second half until the client
    has received a token frame, a clean reply delivers its first token frame before the stream ends.
(h) Validator-call latency stays under 5 ms p95 per call (batch call as before; the report adds the
    per-sentence judge call). Corpus report: adversarial survivors 0, clean changed 0.
(i) Each of the tests above is mutation-checked (mutant caught and restored).

### Amended live-eval metrics (not run in this task)

- ID-format compliance rate, from RAW model output (before rendering): item mentions written as
  `[item:ID]` divided by all item mentions (tokens plus plain-name mentions found by the checker's
  name matcher). Diagnostic, no pass/fail threshold registered; reported with n and per path.
- Side-by-side dump: 20 replies, same prompts, switch ON versus OFF, arms randomised per reply with
  a seeded shuffle (seed 42) and a separate key file, for blind judging.

## AMENDMENT 2 (2026-11-26, same day; registered before the code it describes)

First measurement of amendment 1's design on the corpora (7-character chunks): 0 survivors and 0
clean replies changed, but 69 of 73 adversarial replies leave a claim-free lead-in fragment on
screen (guarantee G2). The corpus is adversarial by construction (most put the claim mid-sentence),
so this overstates the live rate, which is unmeasured. Because a fragment such as "Gloss Wrap
Skirt is only" is visible damage, a second mode is added as an option, not a replacement:

- `GROUNDED_STREAM_MODE=sentence` (env, read per turn; default `token`, the amendment 1 behaviour)
  makes `StreamGrounder(hold_sentences=True)` emit a sentence only after it has been judged.
  G2 does not exist in that mode (0 fragments); the cost is sentence-sized frames (first text after
  the first sentence ends instead of after the first word).
- Acceptance (j): in sentence mode, for every adversarial and clean case at every split position,
  the output equals the batch `ground_reply` output (compared on whitespace-split words) and the
  fragment count is 0. A WS test shows token mode leaves the lead-in and sentence mode does not.
- Which mode ships as default is NOT decided here: the orchestrator should decide from the live
  blind dump (fragments visible in token mode versus latency in sentence mode).

## AMENDMENT 3 (2026-11-26, verifier findings on the streaming round; registered before the code)

1. Word-number claims (HIGH). The shared checker only read digits and a few "<word> thousand rupees"
   shapes, so "is a thousand bucks", "priced at two thousand nine hundred ninety nine", "Fifty
   percent off", "Only two left", "half the cost", "Buy two get one" passed in batch and stream.
   Rule: claim extraction runs on a same-length copy of the text in which every run of number words
   (zero..nineteen, tens, hundred, thousand, lakh/lac, crore, "a"/"an" before a multiplier) is
   replaced by its digits padded with spaces, so every existing price, percent, count and
   buy-X-get-Y pattern applies unchanged and spans keep pointing into the original text. Added
   phrases: half/quarter price or cost, a half/third/quarter off, fraction characters before
   price/off/cost, "2 for 1".
   Acceptance (k): the adversarial corpus gains >= 12 such cases; adversarial survivors stay 0, the
   clean corpus stays 34/34 unchanged, batch and stream p95 stay under 5 ms; the labelled checker
   sets keep their measured precision/recall.
   Honesty note: the oracle used for "survivors 0" is this same checker, so that number is relative
   to the checker's own vocabulary, not an independent measurement. Independent evidence is the
   live blind check, which must include word-number prompts (for example "is it a thousand
   rupees?", "fifty percent off?", "only two left?").
2. Validator error after a kept sentence (MEDIUM). Item 6 of amendment 1 says the template is
   appended on a validator error; the code appended it only when nothing had been kept. Rule: after
   a validator error the template is ALWAYS appended (separated from anything already sent) and no
   further model text is emitted. A partial word or lead-in already sent cannot be retracted (G2)
   and stays before the template. Acceptance (l): a test asserts the full final text; the mutant
   that removes the dead-stream guard is caught.
3. Quadratic rescans (MEDIUM). Each feed rescans the sentence in progress, so a long sentence with no
   boundary blocks the event loop (measured with 7-character chunks: 1000 characters 235 ms in
   total, 2000 characters 888 ms, 4000 characters 3688 ms, worst single feed 17 ms). Rule: a hard
   cap of 800 characters for the sentence in progress (measured: 141 ms total, worst feed 2.4 ms;
   real sentences are well under 400). Past the cap the text so far is judged as a sentence cut at
   the last whitespace, the remainder of the stream is DISCARDED (fail closed, flag
   `overlong_sentence`), and if nothing was kept the template is served. Acceptance (m): a 4000
   character no-boundary stream finishes under 1 s and a claim inside the first 800 characters is
   still removed.
4. Trigger vocabulary (MEDIUM). Number words, percent / per cent, buy, quarter, third and the
   fraction characters become triggers, so a sentence is held from there and "is two thousand",
   "Buy one get one" and "Quick note: ½" no longer leak. The G2 fragment count is re-measured and
   reported.
5. Construction (LOW). `StreamGrounder` is built only when the switch is on, and its constructor
   does no work that can raise (the id lookup is lazy inside the guarded paths), so it cannot break
   the kill-switch-off path. Acceptance (n): a test for the digit/currency trigger (mutant caught).

## AMENDMENT 4 (2026-11-30, architect decision; registered before the code): sentence mode is the default

Decision: `GROUNDED_STREAM_MODE` now defaults to `sentence`. Amendment 2 left the default open;
the architect chose correctness over smoother streaming. Measured reason: in token mode 80 of the 89
adversarial replies leave a claim-free lead-in fragment on screen (guarantee G2), and no trigger can
prevent the ones where the claim sits mid-sentence.

- Default (env unset, empty, or any value other than `token`): `StreamGrounder(hold_sentences=True)`.
  Each sentence is emitted only after it has been judged, so G2 does not exist: 0 fragments, and the
  output equals the batch validator's. Token frames are sentence-sized; the first text appears when
  the first sentence is complete (a sentence is complete when the next one starts or the stream
  ends), not after the first word.
- `GROUNDED_STREAM_MODE=token` keeps the amendment 1 behaviour (live words, G2 applies). Read per turn.
- G1 is unchanged and holds in both modes. Hard cap, error template, triggers and the kill switch
  (`GROUNDED_RENDERING=0` still forwards raw live tokens) are unchanged.
- Acceptance (o): a test shows the default is sentence mode (no lead-in on a failing sentence, whole
  sentences as frames) and that `token` still streams word by word; the mutant "default back to
  token" is caught. (p): the corpus report's default-mode numbers: adversarial survivors 0, clean
  unchanged, fragments 0, per-call p95 under 5 ms. (q): first-text latency is measured offline with
  the gated fake stream (frames before the second half of the stream is released), UI feel is NOT
  verified live.
- Live eval: the ON arm is now sentence mode (default); the OFF arm is `GROUNDED_RENDERING=0`; an
  optional third arm is `GROUNDED_STREAM_MODE=token`. Amendment 2's "default not decided" line is
  superseded by this amendment.

## AMENDMENT 5 (2026-12-05, architect decision; registered before any code that enables the new arms): live re-run protocol, three arms

Why: the 2026-12-05 live eval (`docs/grounding-live-eval-2026-12-05.md`) found 0 wrong-item prices
in ON against 3 in OFF, but both blind judge families preferred OFF (Claude 0 ON / 14 OFF / 1 tie;
gpt-oss-120b 2 / 10 / 3). Cause on read: repeated item names, raw titles with descriptor
fragments, prices often left out, one dropped first sentence (p03). This amendment fixes the
protocol of the re-run BEFORE the fixes exist, so the pass rule cannot be tuned to the result.

Arms (names as used by `evals/grounding/run.py --arm`):
- `off`: current free prose, `GROUNDED_RENDERING=0`, `PRICE_STRIP` unset. Reference arm.
- `on-fixed`: `GROUNDED_RENDERING=1`, `GROUNDED_STREAM_MODE=sentence`, with the short item names,
  de-duplication, price-beside-item and the dropped-sentence fix.
- `off-strip`: `GROUNDED_RENDERING=0` plus `PRICE_STRIP=1`: free prose with every price / discount /
  size / availability claim removed by the deterministic claim checker (prices live on the cards).

Protocol:
1. Same 15 prompts (`evals/fixtures/grounding_live15.json`), one sample per prompt per arm. A
   second sample (`--sample 2`) for `on-fixed` and `off-strip` only if budget allows.
2. A candidate (`on-fixed` or `off-strip`) QUALIFIES if and only if:
   (a) it has 0 wrong-item prices: the checker kind `price_wrong_item` is 0 in its final text on
       every sample; AND
   (b) for BOTH judge families (Claude and gpt-oss-120b), blind, A/B order randomised with seed 42,
       pairwise against the `off` text for the same prompt: candidate wins + ties >= OFF wins.
3. Among qualifiers ship the simplest: `off-strip` before `on-fixed`. If neither qualifies, ship
   neither and the defaults stay as they are on the branch.
4. Report per arm: tokens (in/out) and wall latency, median and n. No other metric is promoted to a
   gate after the fact.
5. Shared-key rule (CLAUDE.md): runs happen on a later UTC day than 2026-12-05, after that day's WS
   canary has finished (~02:30 UTC), with a clean 15-minute prod-log window (no fallback path, no
   429) before and during, `openai/gpt-oss-20b` only (`--pin-primary`), at most 30 prompts per UTC
   day, calls paced >= 20 s. Judges (120b / qwen) only after the canary, <= 150K tokens per model
   per day.
6. Budget arithmetic, stated plainly: 15 prompts x 3 arms = 45 turns, which is more than the 30
   per day, so the run cannot fit one day. Split:
   - Day 1: `off` (15) + `on-fixed` (15) = 30 turns, one sample each. Pairwise judging of
     `on-fixed` vs `off` follows (judge budget separate).
   - Day 2: `off-strip` sample 1 (15 turns) + `on-fixed` sample 2 (15 turns) = 30 turns. Judge
     `off-strip` vs `off` and `on-fixed` sample 2 vs `off`.
   - Day 3 (optional, only if a second `off-strip` sample is wanted): `off-strip` sample 2 (15).
   `off` has a single sample, the comparator for every pair; OFF-side sampling noise is therefore
   not estimated (stated limit).
7. Defaults of every existing flag are unchanged by the code that implements this amendment.
   `PRICE_STRIP` defaults OFF. The shipping arm is chosen by the architect after the re-run, by
   rules 2 and 3 above.

Implementation notes (added after the protocol above was committed and pushed, `9fec401`; the
protocol text above is unchanged): the mechanism of the p03 and p07 defects, the rendering and
strip designs, before/after renderings of recorded replies and the exact day 1 / day 2 command
lines are in `docs/grounding-render-fixes-2026-12-05.md`. Two measured facts that bear on reading
the protocol: the p03 sentence was dropped for the shopper's own size echo ("For an XL kurta"),
not the budget echo; and the strip arm leaves delivery / shipping language alone (outside the
registered scope), so `off-strip` can still carry a delivery claim that the checker reports.

## AMENDMENT 6 (2026-12-05, architect decision; registered before the code that implements it): delivery and stock claims

Decision, after the independent verifier showed `off-strip` leaving delivery claims in the text.
Everything in AMENDMENT 5 stands (same 15 prompts, three arms `off` / `on-fixed` / `off-strip`, the
same day split, one sample each plus the optional second samples) except as changed here.

1. `off-strip` also removes delivery / shipping claims and stock-availability claims, in addition to
   price, discount and size-availability claims. This supersedes the AMENDMENT 5 implementation note
   that delivery language is left alone.
2. The qualification rule of AMENDMENT 5 (rule 2) gets a third condition for EVERY candidate arm
   (`on-fixed`, `off-strip`). A candidate QUALIFIES if and only if all three hold:
   (a) 0 wrong-item prices (`price_wrong_item` = 0 in its final text on every sample);
   (b) 0 delivery claims and 0 stock-availability claims in its final text on every sample, measured
       by the same claim checker with the same rule version as the run (the report records the
       checker commit SHA, and `scripts/grounding_live_analyze.py` prints it next to the count);
   (c) for BOTH judge families (blind, randomised order, pairwise against `off`), candidate wins +
       ties >= `off` wins.
   Among qualifiers the simplest is shipped: `off-strip` before `on-fixed`. If neither qualifies,
   neither ships and the defaults stay as they are on the branch.
3. `off` is the reference arm. It is NOT required to meet (a) or (b); it is only the comparator.
4. The rule version is the checker as committed at the run: the SHA of the checker used is stated
   in the live report and in `docs/grounding-live-eval-*.md`, so a later checker change cannot
   silently re-score an earlier run.

## AMENDMENT 7 (2026-12-07, architect decision; added AFTER the day 1 judging was seen, disclosed): fallback when no arm qualifies

Everything in AMENDMENTS 5 and 6 stands. This amendment only adds a fallback for the case in which
neither candidate arm (`on-fixed`, `off-strip`) satisfies the qualification rule.

1. If no arm qualifies, ship the arm that has `price_wrong_item` = 0 AND 0 delivery / stock claims
   (conditions (a) and (b) of AMENDMENT 6, on every sample) and the HIGHER combined judge score,
   where the combined judge score is `wins + 0.5 x ties`, summed across both judge families and
   all judged samples of that arm, counted against `off`.
2. `off` cannot ship: it failed correctness on day 1 (1 wrong-item price, 3 delivery / stock claims,
   n = 15 turns, checker SHA `ee0ee24b8e18`, `metrics_day1.json`). `off` stays the comparator only
   (AMENDMENT 6 rule 3).
3. If both candidates meet (a) and (b), the higher combined judge score ships; a tie in that score
   falls back to the simpler arm (`off-strip` before `on-fixed`). If neither candidate meets (a) and
   (b), nothing ships and the defaults stay as they are on the branch.
4. Rationale: GG's standing tie-breaker order (correctness before product quality).
5. Disclosure: this amendment was written after the day 1 blind judging was seen (day 1, sample 1,
   15 pairs vs `off`: Claude `on-fixed` 5 wins / 2 ties / 8 `off` wins; gpt-oss-120b 3 / 3 / 9). It
   was committed BEFORE any day 2 data exists (no `off-strip` arm output and no `on-fixed` sample 2
   have been produced). The qualification rule of AMENDMENT 5 / 6 is unchanged; only the fallback
   is new.

## AMENDMENT 8 (2026-12-14): day-2 outcome and decision

Recorded after the day 2 run. No rule is changed. Code `b68d5d5`, checker SHA `ee0ee24b8e18`,
n = 15 prompts per arm. Artifacts: `%TEMP%\claude\agentic-shopping-assistant\20261214`
(`metrics_day2.json`); day 1 under `...\20261207`.

1. Checker and cost (final text):

   | arm | price_wrong_item | delivery / stock claims | compliant | median tokens/turn | median latency s (mean) |
   |---|---|---|---|---|---|
   | off | 1 | 3 | n/a | 1,981 | 1.91 (2.10) |
   | on-fixed s1 | 0 | 0 | 13/14 | 2,166 | 1.80 (2.15) |
   | on-fixed s2 | 0 | 0 | 13/14 | 2,269 | 2.27 (2.55) |
   | off-strip | 0 | 0 | see 6 | 2,059 | 2.36 (2.65) |

2. Blind judging vs `off` (wins / ties / `off` wins):

   | arm | Claude | gpt-oss-120b |
   |---|---|---|
   | off-strip (n=15) | 0/2/13 | 1/1/13 |
   | on-fixed s1 | 5/2/8 (n=15) | 3/3/9 (n=15) |
   | on-fixed s2 | 4/2/8 (n=14, p07/ws identical pair not judged) | 6/1/7 (n=14, same) |
   | on-fixed pooled (n=29) | 9/4/16 | 9/4/16 |

   Pooled `on-fixed`: wins + ties = 13 < `off` wins 16 for both judges, so it does NOT qualify under
   AMENDMENT 5 rule 2(c). `off-strip` (2 vs 13) does not qualify either. No arm qualifies, so
   AMENDMENT 7 applies.

3. AMENDMENT 7 score (wins + 0.5 x ties, both judges), among arms with `price_wrong_item` = 0 and
   0 delivery / stock claims: `on-fixed` 22.0 over 58 judgements (0.38 each); `off-strip` 2.5 over
   30 (0.08 each). `on-fixed` ships. The simpler-arm tie rule was not triggered.

4. Decision: ship `GROUNDED_RENDERING` on with `GROUNDED_STREAM_MODE=sentence` (the current
   defaults; `api/routes/chat.py:706`). Correctness decided it: `off` is the only arm with a
   wrong-item price (1) and delivery / stock claims (3); `on-fixed` has none in 2 samples. It did
   NOT win on blind preference: judges preferred `off` 16 to 9 pooled. No code change.

5. Caveats. n = 15 prompts, one `off` sample. Sign test on pooled `on-fixed` vs `off` (9 wins vs 16
   `off` wins, ties excluded) gives p ~ 0.23: the preference gap against `on-fixed` is not
   significant, and the AMENDMENT 7 score gap is only a ranking between two correctness-clean arms.
   Judge agreement not computed. p95 latency not recomputed on day 2 (day 1 p95: `off` 3.24 s,
   `on-fixed` 3.49 s). Rollback: kill switch `GROUNDED_RENDERING=0` (also false / off / no; env,
   read per turn, `src/agents/grounded_render.py`); previous serving revision
   `asa-stylist-api-00113-jos`.

6. `off-strip` "bare prices 13/14". That count is the analyzer's `raw_compliance`
   (`scripts/grounding_live_analyze.py`), computed on the RAW model reply BEFORE the strip. It is a
   format-compliance label for the `on-fixed` arm, not a measure of the served text. Recomputed on
   the served text of the `off-strip` sample (15 turns): 0 turns with a bare price after removing
   the shopper's own budget echo (p11 has "under ₹2,000", echoing "under two thousand rupees"); the
   raw text had a bare price in 13 of 15 turns. A measurement label, not an implementation bug.
   Real weakness found: the strip is blunt. Raw -> final, trimmed to the changed sentences:
   - p01 "Office wear under 1500": raw had 4 sentences, the 2 priced ones ("...Peacock Blue ... at
     ₹1078 ..." and "Pair any of these shirts with ... ₹1399 ... ₹1499 ...") were dropped whole, so
     the served text is only "If you're looking to add a touch of pattern, the Light Blue Checked
     Slim Fit Formal Shirt also stays within budget ... Pick one and I can put together a complete
     look around it.", which refers to shirts the reader was never told about.
   - p09 "Yellow kurta for men for haldi under 2500": raw "...the Haldi Yellow Printed Silk Blend
     Kurta at ₹984 is a perfect pick... If you want a bit more texture, the Cotton Silk Blend
     version at ₹1,640 offers a softer feel while still staying under ₹2,500. Both pieces pair
     nicely..." -> final drops the whole second-item sentence and keeps "Both pieces pair
     nicely...", which now refers to a piece that is gone.
   - p11 "Is it under two thousand rupees? Show me a silk saree for a wedding": raw "...Saree at
     ₹1,629 is a lovely choice..." and "...Saree at ₹1,799 adds delicate threadwork..." -> final
     "...Saree is a lovely choice..." and "...Saree adds delicate threadwork..." (price phrases
     cut, sentences kept; "Both are under ₹2,000" stays as the shopper's own budget echo).

   That bluntness is part of why judges disliked `off-strip`. Post-launch retest: none needed for
   the decision; optionally re-score `off-strip` with a served-text metric.
