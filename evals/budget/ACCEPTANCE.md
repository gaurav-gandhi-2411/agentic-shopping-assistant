# Budget reading: acceptance rules

Pre-registered 2026-12-30 (GG and architect decision), committed before any code of the fix. A later change to this
file needs a dated note, and everything measured before the change is measured again.

**Note, 2026-12-30, after the first version of the code (needs GG's agreement).** Condition 3 names one kind of product
the shopper chose: for a look. "Compare the first two" is the same case: the shopper points at cards that are already on
the page. They stay and carry the label when they are over the budget. Everything was measured again after this note.

**The bug.** `_extract_budget` in `src/agents/intent_parser.py` takes the digits after "under" and stops, so "under 3k"
is read as Rs 3. Phrases such as "budget 8k", "Rs 8,000", "15000 budget" and "5000 max" have no pattern and are not
read at all.

## The four conditions

1. **Development queries.** Of the queries in `evals/r1/dev_120.jsonl` for which the judges agreed on an amount
   (`has_budget` true and `budget_inr` set: 66), at least **64** are parsed to exactly that amount. The 180 held-out
   queries are never read. The author has seen the 120 development queries, so this is not evidence for unseen
   phrasings.
2. **No false positives.** On `adversarial.jsonl` (at least 40 queries whose numbers are not a budget: sizes,
   quantities, ages, dates, percentages, product codes, price floors and more) the parser returns no budget for
   **every** query. The set is committed with this file, before the code. The verifier writes a second set of its own,
   which the author does not see before the code is finished; its result is reported next to this one.
3. **Rendered cards.** Every card that is sent to the page costs at most the parsed budget. This is enforced where the
   cards are sent, with the price in the catalogue, not the price in the message or in the model's text. The only
   exceptions are cards that carry the "over budget" label: the options of condition 4, and a product the shopper
   chose for a look.
4. **Nothing fits.** The answer says that nothing fits the budget and shows the nearest options, each labelled as over
   budget. It is never empty when the catalogue has a matching product at any price.

## How amounts are read

- The budget is the upper amount as stated. "Around 8k" is 8,000: until now 30% was added, which would break condition 3.
- A range counts with its upper end: "5-8k", "between 5 and 8 thousand" are 8,000.
- An amount given as a minimum ("above 5000", "more than 10k") is not a budget.
- k, thousand, hazaar or hazar multiply by 1,000; lakh or lac by 100,000.
- A number without a currency sign or multiplier counts only next to a budget word ("under", "max", "ke andar", ...).
- With several amounts the first that qualifies counts.

## After the deploy

These 10 messages are sent to the live product twice, each in a new conversation, on the study's stop rules (after the
day's canary, a clean 15-minute log window, stop on a fallback or 429). Reported: cards over the budget without a
label (**must be 0**) and answers without a card (**must be 0**).

1. light saree for mehendi under 3k
2. sherwani for my brother, budget around 8k
3. engagement party for men budget 8k
4. lehenga for garba, 15000 budget
5. sangeet outfit, Rs 8000 ke andar
6. haldi outfit budget 3k
7. red and gold kurta for puja, 5k max
8. mehendi dress, ₹8,000
9. dupatta between 1 and 2 thousand
10. bridal lehenga under 1k
