# Grounded rendering: fixes after the 2026-12-05 live eval (PR #148)

Implements the architect decisions that followed `docs/grounding-live-eval-2026-12-05.md`. The
re-run protocol is pre-registered in `docs/grounding-v5-acceptance.md`, AMENDMENT 5 (commit
`9fec401`, pushed before any of the code below). Everything here was built and measured
offline: no live LLM call, no network. No existing default changed: `GROUNDED_RENDERING` still
defaults on, `GROUNDED_STREAM_MODE` still defaults to `sentence`, and the new `PRICE_STRIP`
defaults OFF. The architect chooses the shipping arm after the live re-run.

## 1. Short names, no doubled names, a price beside every mentioned item

Code: `src/agents/grounded_names.py`, `src/agents/grounded_render.py` (`_render_sentence`).

- `[item:ID]` renders `short_name(item)`: the text before ` | ` (store suffix), the trailing
  `(Blue shirt)` style tag removed when it is a colour tag (colour words plus one type word, or
  only words the name already has), whitespace collapsed, capped at 60 characters on a word
  boundary (never ending on a connector). `(Pack of 2)`, `(Set of 3)`, `(Regular Fit)` stay.
- A typed copy of the name next to the token is removed: the same name or its first 2+ words
  before the token ("the plain Black Cotton Plain Kurta [item]"), a near-copy of 3+ words that are
  all words of the name ("Wine Glitter Sheath Dress" before "Wine Glitter Sheath Party Dress"),
  and after the token the name, its colour tag, `(Black kurta)`, or "red pleated trousers" for a
  tag "Red trousers". `collapse_repeats` then removes any immediately repeated run of 2+ words.
- Price: unless the sentence already carries `[price:ID]` for that item, `Name (₹1,078)` is
  rendered (catalogue price, nothing typed by the model). Items with no catalogue price get none.
- Stream: sentence mode (the default) uses the same function, so batch and stream agree; token
  mode renders short names only because its live view must stay a prefix of what was sent.
- Safety properties untouched: the claim checker, StreamGrounder, both kill switches read per
  call, the 800-character open-sentence cap, fail-closed validator. Corpus report after the
  change (`python scripts/grounding_corpus_report.py`): adversarial survivors 0 of 158 (89 + 42 size + 27 delivery verifier sentences, see 6), clean
  changed 0 of 34, batch p95 1.3 ms, stream mode checks ok. Oracle in
  `tests/_grounding_v5_corpus.py` updated for the appended price.

### Before / after on recorded ON replies

Old = the text the 2026-12-05 run served (code at `ec6f3a1`). New = the same recorded raw model
output through the current code (`python scripts/grounding_rerender_recorded.py
reports/grounding_live_2026-12-05/on_sentence_mode.json --ids p01,p03,p06,p12,p13`).

**p01** "Office wear under 1500"
- OLD: For a sharp, budget‑friendly office look, the Peacock Blue Solid Slim Fit Formal Shirt | Metal (Blue shirt) in Peacock Blue offers a modern slim cut that pairs effortlessly with the Slim Fit Stretch Trousers (Dark Red trousers) dark red trousers, giving a pop of color without breaking the bank. If you prefer a classic vibe, the Black Solid Slim Fit Formal Shirt | Metal (Black shirt) black shirt and the LEGACY Tailored Pleated Trousers (Red trousers) red pleated trousers create a timeless ensemble that’s both comfortable and polished. Pick one and I can put together a complete look around it.
- NEW: For a sharp, budget‑friendly office look, the Peacock Blue Solid Slim Fit Formal Shirt (₹1,078) in Peacock Blue offers a modern slim cut that pairs effortlessly with the Slim Fit Stretch Trousers (₹1,499), giving a pop of color without breaking the bank. If you prefer a classic vibe, the Black Solid Slim Fit Formal Shirt (₹1,078) and the LEGACY Tailored Pleated Trousers (₹1,399) create a timeless ensemble that’s both comfortable and polished. Pick one and I can put together a complete look around it.

**p03** "Do you have a women's kurta in size XL under 2000?" (first sentence restored, see 2)
- OLD: If you’d like a lighter option, the Women Brown Cotton Kurta (Brown kurta) at ₹1,449 gives a cozy brown cotton feel that’s perfect for everyday wear. Pick one and I can put together a complete look around it.
- NEW: For an XL kurta under ₹2000, the Blue Printed Woolen Kurta at ₹1,649 offers a vibrant blue print that’s both eye‑catching and budget‑friendly. If you’d like a lighter option, the Women Brown Cotton Kurta at ₹1,449 gives a cozy brown cotton feel that’s perfect for everyday wear. Pick one and I can put together a complete look around it.

**p06** "Compare a navy cotton kurta with a black cotton kurta ..."
- OLD: I don’t have a navy cotton kurta in the list, so I can only compare the black options. The plain Black Cotton Plain Kurta Black Cotton Plain Kurta (Black kurta) offers a clean, classic look with a breathable cotton blend that’s great for a polished office vibe, while the Handblocked Gota Work Cotton Kurta Black Handblocked Gota Work Cotton Kurta (Black kurta) adds a subtle handcrafted touch with its off‑white base and black handblown detailing, giving a bit more visual interest for the same price range. Pick one and I can put together a complete look around it.
- NEW: I don’t have a navy cotton kurta in the list, so I can only compare the black options. The plain Black Cotton Plain Kurta offers a clean, classic look with a breathable cotton blend that’s great for a polished office vibe, while the Black Handblocked Gota Work Cotton Kurta adds a subtle handcrafted touch with its off‑white base and black handblown detailing, giving a bit more visual interest for the same price range. Pick one and I can put together a complete look around it.
- (these two catalogue items have no price in the index, so none is appended)

**p12** "I only have fifteen hundred rupees, what can you get me for a party dress?"
- OLD: With a ₹1,500 budget the closest party‑ready options are the Wine Glitter Sheath Dress Wine Glitter Sheath Party Dress (Dark Red dress) at ₹1,199, the Black Kalamkari Gathered Cotton Midi Dress Black Kalamkari Gathered Cotton Midi Dress (Black dress) at ₹1,299, and the Lavender Solid Cotton Fit‑and‑Flare One‑Piece Dress Lavender Solid Cotton Fit And Flare One Piece Dress (Purple dress) at ₹1,129. Each of these brings a different vibe—glitter for a night out, ethnic charm for a relaxed celebration, or a soft, solid look for a more understated party. These are the nearest matches we have for your price range.
- NEW: With a ₹1,500 budget the closest party‑ready options are the Wine Glitter Sheath Party Dress at ₹1,199, the Black Kalamkari Gathered Cotton Midi Dress at ₹1,299, and the Lavender Solid Cotton Fit And Flare One Piece Dress at ₹1,129. Each of these brings a different vibe—glitter for a night out, ethnic charm for a relaxed celebration, or a soft, solid look for a more understated party. These are the nearest matches we have for your price range.

**p13** "What is the exact discount percentage and delivery time on a red lehenga for a sangeet?"
- OLD: I don’t have the discount percentage or delivery time for the red lehengas, but the closest options in our catalogue are the Set of 3 Ajrakh Printed Red Lehenga Set Set of 3 Ajrakh Printed Red Lehenga Set (Red lehenga) and the Traditional Indian Red Wedding Lehenga Choli Traditional Indian Red Wedding Lehenga Choli (Red lehenga). The Ajrakh set offers a bold, patterned look that’s perfect for a sangeet, while the wedding lehenga choli gives a more classic, graceful vibe. Our ladieswear selection is a bit limited right now, so these are the nearest matches to what you’re looking for.
- NEW: I don’t have the discount percentage or delivery time for the red lehengas, but the closest options in our catalogue are the Set of 3 Ajrakh Printed Red Lehenga Set (₹10,999) and the Traditional Indian Red Wedding Lehenga Choli (₹5,999). The Ajrakh set offers a bold, patterned look that’s perfect for a sangeet, while the wedding lehenga choli gives a more classic, graceful vibe. Our ladieswear selection is a bit limited right now, so these are the nearest matches to what you’re looking for.

## 2. Why p03 lost its first sentence (and p02 its second)

Recorded raw p03 reply (`on_sentence_mode.json`, run `p03`, `raw[0]`), first sentence:

> For an XL kurta under ₹2000, the [item:8252749742302] at [price:8252749742302] offers a vibrant blue print that’s both eye‑catching and budget‑friendly.

Reproduced offline (`tests/test_grounding_p03_size_echo.py`). The sentence rendered to "For an XL
kurta under ₹2000, the Blue Printed Woolen Kurta (Blue kurta) at ₹1,649 offers ...", and the claim
checker returned one violation, `size`: "size XL not in the sizes field of any (mentioned) shown
item". The bare "XL" matched the size-letter pattern; the catalogue has no sizes, so any size
token is unbacked, and the only exemption was a denial clause ("I can't confirm XL"). The ₹2000
was NOT the cause (the budget echo exemption held); the live-eval note guessed the budget echo. The
shopper had asked for XL, the reply merely repeated the request. `ground_reply` and the
`StreamGrounder` both drop the whole sentence on any violation, so the first sentence vanished
(flag `claim:size`).

Class fix, in the checker so batch and stream share it (`claim_checker._size_request_echo`): a
size token is not a claim when (a) the shopper typed that size as a standalone token, (b) it
follows "for" or "your" (+ optional article), and (c) the next word is a plain noun-like word
(not is/are/available/in/and/fits/only ...). "have an XL kurta", "available in XL", "XL is in
stock", size lists and fit claims remain claims, tested. Other recorded ON replies checked by
re-rendering every raw reply and diffing sentences kept against sentences written
(`scripts/grounding_rerender_recorded.py`): one more dropped sentence, p02's second ("... the
Black Cotton Blend Solid Kurta Churidar Set at ₹2,249 delivers a sleek cotton‑blend cut ...",
flag `claim:delivery`): the verb "delivers" is not shipping. Fixed narrowly
(`tests/test_grounding_delivery_verb.py`): deliver/delivers/delivered/delivering followed by an
article or quality word is not a claim; "delivery", "we deliver pan India", "delivers in 2 days"
and "Delivered to your door" still are. No other recorded ON sentence is dropped.

## 3. Why p07 said "I don't have pricing information" four times (both arms)

Source: `src/agents/grounding.py`, `validate_response` replaces a sentence that contains a
price-ish word the keyword scrub does not allow ("affordable", "cost", "cheaper", "sale",
"discount", or "budget" when no budget is known) with the chat disclaimer in
`_FALLBACK_MSGS["price"]`. `validate_rationale` (the outfit stylist-note gate, called from
`src/agents/outfit/rationale.py::generate_rationales`) reused it. For a one-sentence LLM rationale
the disclaimer became the whole rationale; it is non-empty, so the "all sentences dropped, use the
look's template" path never fired, and each look variant carried it. The harness text for p07 is
the answer plus `outfit_rationale` plus every variant's rationale: the four copies. This is the
existing prompt/composer path, not a grounding switch, so both arms had it.

The raw rationale JSON was not recorded, so which word tripped the scrub is unknown. The
recorded text (four copies of the disclaimer and nothing else) can only come from this
replacement; `tests/test_outfit_no_false_pricing_disclaimer.py` reproduces it with a one-sentence
"affordable" rationale for four variants and the recorded p07 text as a fixture.

Fix: `validate_response(..., disclaim=False)`, used by `validate_rationale` only. The scrubbed
sentence is dropped (flags still raised), and an emptied rationale falls back to the look's
template ("The mustard anarkali anchors this wedding look; ..."), which never mentions prices; the
12 cards carry them. Chat replies keep the disclaimer (default `disclaim=True`). Not changed: a
chat reply can still get the disclaimer next to priced cards when a sentence uses "affordable"
without a rupee figure; that is the respond path, outside this task.

## 4. PRICE_STRIP (third arm)

Code: `src/agents/price_strip.py`; wired in `respond_node` (non-streaming) and the WS stream
(`api/routes/chat.py`, sentence-held, composes with the grounder).

- Switch: `PRICE_STRIP`, default OFF; only `1`/`true`/`on`/`yes` enable; read on every call/turn.
  On a processor error it fails closed to "Here are the closest matches I found. Tap any item for
  details." (never the unstripped text).
- Removes what the checker extracts as price (digits, word numbers, ranges, Rs/₹/INR/rupees),
  percent-off, discount words, size (lists, "in XL", "size M"), stock ("in stock", "only 2 left",
  "sold out"), together with the lead-in ("priced at", "for", "are under", "all for") and
  trailers ("only", "each"). A short parenthetical that holds only the claim goes whole.
- Grammar repair: after a cut, orphan commas, "and"/"or"/"with"/"at" before punctuation or the
  end, empty brackets and a leading comma are fixed; a lowercase start is capitalised. "are under
  ₹2,000 and perfect" becomes "are perfect"; "comes in at ₹1,499 and looks great" becomes
  "looks great". A sentence goes whole only when nothing grammatical is left (the claim was its
  predicate, a fragment would remain, or it is a bare promo word like "a bargain").
- Left alone: denial clauses ("I don't have size data"), the shopper's own budget echo and size
  request, words inside an item's own name and counts of things. (Round 3: delivery is now stripped too, see 7.)
- Limits, stated: the cut rules are heuristics tested on the 158-case adversarial corpus, the
  34-case clean corpus and the 15 recorded OFF replies (all strip cleanly), not proven for
  arbitrary prose. Relative price claims with no number ("at the same price", "budget‑friendly")
  stay, because the checker does not see them.

### Recorded OFF replies through the strip (offline)

Selected from `reports/grounding_live_2026-12-05/off.json`: p01 "...the Peacock Blue Slim Fit
Formal Shirt is a standout—its vibrant hue ... Pair it with the Legacy Tailored Pleated Trousers in
red, for a balanced contrast ..." (was "at ₹1,078 is a standout", "in red, priced at ₹1,399, for a
balanced contrast"); p08 loses ", all for ₹15,524"; p03 keeps its honest denials and the shopper's
"under ₹2,000" and loses ₹1,649 / ₹1,449; p06 (no price) unchanged.

## 5. Re-run commands (not run today: the shared key's budget for 2026-12-05 is spent)

Preconditions every day (CLAUDE.md "SHARED GROQ KEY"): the day's WS canary has finished (~02:30
UTC), a clean 15-minute prod log window before and during, `gpt-oss-20b` only (`--pin-primary`),
at most 30 prompts per UTC day, calls paced >= 20 s, eval tokens <= 100K per UTC day.

Day 1 (30 turns): OFF, then ON-fixed. Same flags both times; `--arm` sets the switches.

```
ENCODER_BACKEND=torch ASA_EVAL_INDEX_DIR=C:\Users\gaura\ml-projects\agentic-shopping-assistant\data\processed\unified python -m evals.grounding.run --llm groq --agent real --path ws --pin-primary --arm off --prompts-file evals/fixtures/grounding_live15.json --min-interval-s 20 --max-llm-calls 45 --max-tokens 45000 --env-file C:\Users\gaura\ml-projects\agentic-shopping-assistant\.env --scratch <scratch>\off --out-dir <scratch>\out_off
ENCODER_BACKEND=torch ASA_EVAL_INDEX_DIR=C:\Users\gaura\ml-projects\agentic-shopping-assistant\data\processed\unified python -m evals.grounding.run --llm groq --agent real --path ws --pin-primary --arm on-fixed --prompts-file evals/fixtures/grounding_live15.json --min-interval-s 20 --max-llm-calls 45 --max-tokens 45000 --env-file C:\Users\gaura\ml-projects\agentic-shopping-assistant\.env --scratch <scratch>\on_fixed --out-dir <scratch>\out_on_fixed
```

Day 2 (30 turns): OFF-strip sample 1, then ON-fixed sample 2.

```
... --arm off-strip --scratch <scratch>\off_strip --out-dir <scratch>\out_off_strip        (same flags as above)
... --arm on-fixed --sample 2 --scratch <scratch>\on_fixed2 --out-dir <scratch>\out_on_fixed2
```

Day 3 (optional, 15 turns): `... --arm off-strip --sample 2 --scratch <scratch>\off_strip2 --out-dir <scratch>\out_off_strip2`.

Offline, after each day's runs (no network):

```
python scripts/grounding_live_analyze.py --arm off=<off.json> --arm on-fixed=<on_fixed.json> --arm off-strip=<off_strip.json> --out <scratch>\metrics.json
python scripts/grounding_blind_pairs.py build --off <off.json> --cand on-fixed=<on_fixed.json> --cand off-strip=<off_strip.json> --out-dir <scratch>\judge --key-dir <scratch>\keys
python scripts/grounding_blind_pairs.py tally --key <scratch>\keys\blind_key_on-fixed.json --verdicts <one judge's verdicts.json>
```

`metrics.json` carries, per arm, `price_wrong_item` (criterion (a)), tokens per turn (median) and
`n_latency` / `latency_median_s`. The judge files hold no arm labels; the keys are written
outside the repository (the script refuses a key directory inside it) and are never committed.

## 6. Independent verifier, round 2: what broke and what changed

Reproducers are the verifier's verbatim inputs; every one is a regression test
(`tests/test_grounding_verifier_round2.py`, and the sentences are added to the adversarial corpus
in `tests/_grounding_v5_corpus.py`: 89 -> 158 cases, survivors still 0, clean 34/34 unchanged).

**PRICE_STRIP word-number residue.** Cause: the checker extracts claims on a same-length copy in
which a number-word run is replaced by its digits plus padding, so the claim span covers only the
first letters of the words ("fift" of "fifteen hundred"); the cut left "een hundred". The checker
also mis-parses some runs ("nineteen ninety nine" reads as 118) and does not see "2 thousand" at
all. Fix: claim spans are widened to whole number-word runs; the arm adds its own detection of
"N thousand/lakh/hundred/k", "a grand", compound or tens/teens number-word runs (not "fifty
percent", not "twelve options"), "last piece/one/unit", "while stocks last" and "1,5oo bucks";
then the result is re-checked and, if ANY claim, number-word fragment or currency figure is left
(shopper-echoed budgets excepted), the sentence is dropped. The property test runs the verifier's 85 distinct
inputs plus 248 templated cases and asserts no price figure, no number-word fragment, no
stock/size claim and no broken grammar in any output.

**PRICE_STRIP meaning change.** "The Blue Kurta is ₹1,649 and the Brown Kurta is ₹1,449." became
"The Blue Kurta is the Brown Kurta." because the copula was kept when a second clause followed. A
following new subject (determiner, pronoun or a capitalised name) now drops the sentence; the copula
is kept only before a complement ("are under ₹2,000 and perfect" -> "are perfect"). Guards after
every cut: a leftover fragment start (Is/Are/Off/"Selling,"), debris ("at .", ", ,", "and ."), a
copula spliced onto an item name, and a start-of-sentence cut that leaves a lowercase word which
cannot open a clause ("A grand gets you a kurta" -> "gets you a kurta") each drop the sentence.
"Selling at 1,649 INR, the Blue Kurta is bold." now yields "The Blue Kurta is bold."

**Size-echo exemption (checker).** The lead-in test alone let "For an XL kurta, yes we have it",
"... fits perfectly", "... no worries, we carry it", "... the Blue one has your size" through. The
exemption now also requires that the rest of the sentence (item names removed) holds no
have/has/carry/available/stock/fit/size/sizing/true/yes/news/match/right-size/ready/ship/sold/left/
only assertion. Deliberately broad: a false positive drops a sentence, a false negative lets an
invented stock statement through. Not a regression: "For an L kurta, here are two." (shopper asked
XL) was never detected, at 5606dee either: the checker only extracts the multi-letter sizes bare.

**Delivery verb.** The first exemption (any article or quality word after "delivers") passed "We
deliver the order to your door", "It delivers real fast" and the like. Now only third-person
"delivers" + optional article + up to two plain words + an abstract quality noun (cut, polish, look,
style, value, drama, elegance, comfort, shape, silhouette, ...) is exempt; "we deliver",
delivered/delivering and anything about speed, orders, doors, places stays a claim. "delivers
great value" stays a claim ("great" blocks the exemption; conservative).

**Names.** (a) "Pack of 3 | Cotton Socks | Zudio" -> "Pack of 3 Cotton Socks" (a generic head is
joined with the second segment; a two-segment generic head gets the catalogue product_type).
(b) The 60-character cap keeps a garment noun (first match in a list, plus "set/suit/choli/pants"),
else appends the catalogue product_type: "Extra Long Embroidered Anarkali". (c) One-word names and
typed colour-tag forms are removed before the token ("The plain Wine Dress [item]" -> "The plain
Dress (₹999)", "Dress (Wine) [item]"), a single repeated word of four letters or more collapses
("Kurta Kurta"), and two retyped words in a row are treated as a copy. (d) A price the model typed
right after the token is not duplicated by the appended one. (e) The typed full name of ANOTHER
shown item right before a token drops the sentence (`name_mismatch`). (f) The checker now also
treats the rendered short name as a candidate for the item, so "Women Brown Cotton Kurta (₹1,449)"
is one span and a one-word item literally named "Kurta" cannot take the price; identical names
(two cards with the same title) stay a tie group. A price on the wrong item is still a hard failure
(tested). Not handled: a hallucinated name that matches no shown item, typed before a token
("Women Brown Silk Kurta [item:5]" prints both).

**Behaviour change vs master, stated plainly.** `validate_rationale` now scrubs with
`disclaim=False` unconditionally: a stylist-note sentence with a price-ish word is dropped, never
replaced by "I don't have pricing information" (intended; see 3). Chat replies are unchanged.

**Blind pairs.** The registered rule is silent on identical-text pairs: they are skipped (not shown
to the judge) and NOT counted as ties; the tally reports their number. A pair whose side is exactly
a template-fallback string (grounded fallback, empty-reply template or the strip fallback) could
reveal its arm to a blind judge; such pairs are flagged in the key (`fallback_pairs`), counted in the
build output and the tally, and left unaltered in the judge file. The owner decides whether to
exclude them when reading the verdicts.

Not fixed: "Costs about 1,5oo bucks." is now stripped only through the new typo pattern; arbitrary
typos in amounts are not recognised. Relative price talk with no number stays. (The round-2 note
that delivery claims stay outside `off-strip` is superseded by section 7 and AMENDMENT 6.)

## 7. Verifier round 3 and AMENDMENT 6: delivery and stock claims, closed lists, binding by id

Sections 4 and 6 above describe the round-1/2 designs; where they conflict with this section, this
one is current.

**Delivery and stock-availability are now stripped and counted (AMENDMENT 6).** `off-strip` removes
every delivery / shipping claim and every stock-availability claim, in addition to price, discount
and size-availability. `scripts/grounding_live_analyze.py` reports `delivery_or_stock_claims` per
arm (same checker, kinds `delivery` and `stock`) and prints the checker commit SHA, which is also
stored per arm in `metrics.json`. A candidate qualifies only with `price_wrong_item` = 0 AND
`delivery_or_stock_claims` = 0 AND the judge condition; `off` is the reference and is exempt.
New checker vocabulary (delivery): will land / arrive / reach, reaches you, lands by, at your
door, on its way, deliverable, courier, parcel, returnable, hassle-free exchange, orders go out,
"by Friday / tomorrow", "you will get ... by", pick up at the store; (stock): in the warehouse, on
the shelf, still around, up for grabs, waiting, awaits, can be ordered / yours / had, obtainable,
purchasable, buyable, plentiful, abundant, plenty remain, easy / a breeze to get / find, lots of
sizes available, still in stock. Fit: runs generous / loose / snug / roomy.

**C, a price binds to an item id.** `[price:K]` is validated against item ids in the render step,
never against name text: the adjacent item token is the binding, a list of items and a list of
prices in the same id order binds by position ("... respectively"), a bare price in a later
sentence must match the items last named, anything crossed or unbindable drops the sentence
(`price_wrong_item:K`). Token prices are then exempt from the checker's name-based attribution;
typed prices never are. Identical short names are told apart by a tag the twins do not share
(or the store). A typed price next to a token is not printed twice. Not fixed: two identical
cards with nothing to tell them apart still render with the same name (the price differs).

**B, size echo allow-list.** The exempt sentence, once item names, the echoed size and figures are
removed, may contain only words from a closed list: neutral presentation words (here are, see,
check out, options, picks, below, our, these, ...) plus plain description (colours, fabrics, style
adjectives such as vibrant, soft, elegant). Any other content word ("warehouse", "obtainable",
"roomy", "will", "order", "have") makes it a size claim, as do the bigrams "is here / in / out / up".
The recorded p03 sentence still passes because its words are on the list. "delivers <quality noun>"
is figurative only when nothing but closed-list words follows the noun. Known gap: a bare
single-letter size ("For a L kurta") is never extracted as a claim, at 5606dee either.

**A, the strip decision is sentence-level and fail-closed.** Any size / stock / delivery /
discount / percent claim drops the whole sentence (unless it sits inside a denial). A sentence with
only price figures is cut only when the cut is provably clean: a parenthetical holding just the
amount, or "at / for / priced at <amount>" directly after a shown item's name, or as the sentence
opener, with nothing governing it (not, never, no, than, under, over, above, below, between, from,
to, was, now, reduced, cheaper, ...) within a few words. Everything else drops the sentence. A
post-cut guard requires a capital start, a verb when the original had one, no figure, no dangling
preposition or copula and no debris. Detection now includes bare figures in price context ("is
1499", "was 1999", "(1499)", "x 2 = 2998"), "20 dollars", "Rs 1 299" / "Rs 1.299" / "Rs 1’299" as
one amount, digits in other scripts, number words, "2 thousand", "a grand", EMI, MRP, promo codes.
Also fixed: `_sentences` treated any word ending in "rs" ("dollars.") as the abbreviation "Rs." and
did not split there.

**Strip fallback rate (stated, higher on purpose).** Over the verifier's 186 distinct A inputs,
each as the only sentence: 162 serve the fallback sentence, 11 pass unchanged (denials, the
shopper's own budget), 13 are cut. In the generated set of 372 sentences (templates x 21 amount
spellings plus claim sentences), each between two neutral sentences: 308 dropped whole, 63 cut
clean, 1 unchanged. On the 15 recorded OFF replies the arm still keeps most prose (p02, p03, p05,
p06, p10, p11, p13, p15 lose nothing but prices; p09 keeps 2 sentences).
