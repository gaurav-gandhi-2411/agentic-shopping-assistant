# R1 failure study: how the answers are judged

Pre-registered before the first of the 120 development queries was sent to the live product. It adds to
`../README.md` and changes nothing in it: that file fixes the queries, the split and the run rules, but not how
an answer is judged. A change to this file after the first run needs a dated note here, and the rows judged before
the change are judged again.

**Everything measured here is LLM consensus, not human judgement.**

## Running the queries (`run_dev.py`)

- Only `dev_120.jsonl`, and only when its sha256 equals the pin. The script never opens the held-out file.
- Order: the ids sorted, then shuffled with seed 42. Each day takes the next ones, so any finished day is a
  random sample of the 120.
- One message per new conversation, as a demo visitor sends it. No follow-up message.
- The run starts only when the newest canary of that UTC day that sent its queries has passed.
- The rules of `../README.md` are checked in the live logs before the first query (clean 15 minutes) and before
  every further one. The run stops for the day on: any model other than gpt-oss-20b, any 429, 100,000 tokens used
  by all live traffic in that UTC day, a limit reached at the demo, or logs that cannot be read. At most 20 queries
  per UTC day.
- A query that got no complete answer is kept with its error and is not sent again. It counts as class `error`.

## Checked by code, not by a judge

| field | rule |
|---|---|
| `error` | no complete answer, or the "busy" text |
| `no_products` | a complete answer without a product card |
| `card_over_budget` | the judges of the query set agreed on an amount, and one card costs more than it |
| `stale_row` | a card's product is absent from its store's complete sitemap, or was sold out, in the data of master rehearsal 52312146949 (2026-12-28) |

`stale_row` is a tag next to the classes, not a class. It is reported on its own, because the index changes at the
rollout. A row that went stale after 2026-12-28 is not seen.

## Judged (`judge.py`)

Three local models from three families, the same as for the query set: qwen2.5:14b, gemma2:9b, llama3.1:8b.
Temperature 0, seed 42, one transcript per call, the prompt in `judge_prompt.txt`. **Blind:** a judge sees the
shopper's message, the reply and the cards (title, type, gender or department, colour, price, store). It is not told which
product this is, what the other judges said, what the code checks found, or that failures are looked for in
particular.

| class | true when |
|---|---|
| `wrong_gender` | at least one card is for a gender that the message rules out |
| `wrong_item` | at least one card is not the kind of item asked for |
| `wrong_occasion` | at least one card clearly does not suit the named function, role or tradition |
| `missed_constraint` | a stated colour, fabric, style, size, fit or modesty wish is not met by at least one card |
| `over_budget` | the cards, or the look together when the budget is for all of it, exceed the stated amount |
| `incomplete` | several functions, people or pieces were asked for and only some are covered |
| `misleading_text` | the reply says something the cards contradict, or invents a fact |
| `unhelpful_text` | the reply does not answer the question asked (for example what is appropriate to wear) |

A judge first writes what was asked, what is wrong with each card and with the text, and only then decides.
**Changed before the first query was sent** (2026-12-29): the first version of the prompt asked for the decision
at once, and on an invented exchange with a plain error one judge saw nothing wrong. `make_pilot.py` holds eight
invented exchanges with known answers that were used to check the prompt. They are not in the query set, and
the prompt is not changed after the first query.

A class holds when at least 2 judges say so. At least 2 valid verdicts are needed; otherwise the transcript is
`unjudged` and is reported as such. A transcript may have several classes.

## Reporting (`taxonomy.py`)

- Per class: count, share of the transcripts, and a Wilson 95% interval. A transcript with no class and no code
  check is `no failure found`.
- Agreement per class: Fleiss kappa, and the share of transcripts where all three agree. **A class with kappa below
  0.40 is reported as "judges do not agree" and is not used to rank fixes.**
- Slices: failure class, gender group and explicit budget. Category is descriptive only (`../README.md`).
- Examples: the first 5 transcripts of the class in run order, so they are not picked by hand.
- Transcripts that carry `stale_row` are counted separately in every class.

## Changes after the first query

- **2026-12-29, after the first 39 queries, before any result was tabulated.** The judges got less than the page
  shows: for an outfit, the page adds the look's explanation, and the partner's look as a second message with its own
  products. The transcripts hold both, but `judge.py` passed on neither. Now it does (`shown`), and the code
  checks use the same cards. The prompt, the classes and the thresholds are unchanged. The judging that had begun (one
  judge, part of the rows) was thrown away and every row is judged again. I had seen three of its verdicts, all on
  answers this change does not touch.
- **Same day.** An answer that another model than gpt-oss-20b gave (the fallback that ends a day's run) is kept in the
  transcripts, not judged, and reported as left out. It is not sent again.
- Not covered: the page offers up to three versions of a look. Only the first, which is shown on arrival, is judged.
- **2026-12-30, after 39 queries (all of 2026-12-29).** An independent check of the scripts found gaps. Classes, prompt
  text, thresholds and the run order are unchanged. What changed:
  - **Run rules, stricter.** At most 20 queries per UTC day (GG). The 100,000 tokens count for the UTC day and for all live
    traffic. A stop holds for the rest of that day, in every folder, through one ledger file in the user's home folder (ids,
    times and reasons, no messages). HTTP 429 from the product is a limit, not an answer: it ends the day and the query is asked
    another day. Logs without any model call count as unreadable.
  - **Which model answered** is now read from the live logs for every answer (`checks.json`), not marked by hand.
    Judging and counting refuse an answer without that check.
  - **What the judges see.** The page's product name instead of an internal one with the type added in brackets (this
    touched every card), "More options" under its own heading, the notes about empty places in a look, and the
    page's "Over budget" mark. All answers are judged again. Who a product is for stays on the card, although the page does
    not print it: it stands in for the photo.
  - A judge that is switched off is asked again; its silence is no longer stored as a missing verdict.
  - **Answers without a line in the live logs.** Some replies are fixed texts that no model wrote (three of the 39, all to
    messages with a budget). They count, but only once the logs show a later model call: until then the lines could be missing,
    and the answer stays unchecked, which judging refuses.
  - **Token count.** The reranker logs its model calls in a line of its own, which the limit did not count. The first day
    therefore used about 114,000 tokens, more than the 100,000 allowed. They count now.
  - A query whose answer was lost because the run was killed is kept and not sent again. It is left out: the study failed
    there, not the product.
- **The product changes during the study.** The remaining queries are sent after the budget fix is live. Every class is
  therefore also counted per live revision, and shares from different revisions are not added up.
