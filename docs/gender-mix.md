# Gender handling in plain search: title-conflict exclusion and gender mix

Two changes to plain (non-outfit) search. Outfit mode is untouched. Measured on the local unified
index (112,425 rows), offline, no LLM. Artifacts are under `reports/gender-mix/`; the commit SHA
they were produced at is in the PR body.

## A. Title-conflict exclusion (gendered queries)

**What.** When the query states a gender (the existing detection that sets the gender filter),
rows for which `src.catalogue.cleaning.has_gender_text_conflict(title, gender)` holds are also
excluded. The rule is pushed into the dense and BM25 fetch masks (precomputed per gender at index
load, like the kids mask), so excluded rows cannot crowd the fetch window, and re-checked per
candidate. One `gender_text_conflict_scan` event per gendered query: `query`, `gender`,
`excluded_count` (eligible catalogue rows removed by the rule, not RRF hits), `candidates`.

**Why.** The index-load label fix (HYGIENE_GENDER_FIX) only corrects titles that LEAD with a gender
word. Titles that state the gender mid-title ("... Kurta for Men", "Mens Rakhi", "VASTRAMAY Men's ...")
keep the wrong label. `reports/gender-mix/residual_rows.txt`: after the label fix, 112 rows labelled
women still say Men's/for Men (voylla 83, jompers 23, vastramay 3 = the 109 named by the architect,
plus 3 sukkhi earrings, below). For a women's query "dupatta for women", master showed
"VASTRAMAY Men's Maroon Viscose Dupatta" at rank 1; it is gone after.

**Converse.** 60 rows labelled men have women/girl titles (all vastramay "Girl's' ..."); all 60
are kids-marker rows the kids mask already drops, so the men-side rule changes nothing on this
catalogue today. It is symmetric so a future bad row is caught.

**Known false positive (not changed here).** 3 sukkhi earrings are dual-marketed ("... for Women &
Girls | Jewellery for Men & Boys") but the shared helper flags them; they are hidden from gendered
searches. Fixing the helper would also change outfit mode, so it is left to a separate change.

**Kill switch.** `GENDER_TEXT_CONFLICT=0` (also `false`/`off`/`no`), read on every search.
**Outfit mode.** Only `search_catalogue` (plain search) passes the flag; the composer calls
`retriever.search` directly and keeps its own per-slot check.

## B. Gender mix (gender-free queries)

**What.** `select_results` already alternated women's and men's cards when the query states no
gender, but only among the reranker's 8 picks (`mix_window`). Rule 4b: a gender with fewer than 2
cards among the picks is topped up from deeper in the ranked list, best-ranked first, using only
cards that score at least 0.30 x the best RRF score in the list. Each gender keeps its own rank
order, the existing alternation then interleaves them, unisex/unknown cards never count toward a
gender and are never pulled, and a gender with no card above the floor is not padded. Applied only
when the query fixed no gender (`interleave_genders`); outfit mode never calls `select_results`.

**Why.** Live gate on master d3ae99e: "Haldi kurta set" showed 4 men's kurta sets at Rs 16,499-36,750
and 1 women's; "Office wear under Rs 1,500" showed 4 men's shirts and 1 women's top. The pool held
women's items (Haldi: 14 men / 6 women, first woman at rank 13), but the reranker's 8 picks held
almost none, so the alternation had nothing to alternate.

**Decision and alternatives rejected.**
- Chosen: top-up inside `select_results` (one new keyword, ~30 lines, reuses the existing
  alternation, store cap, dedup, budget and result gates, which run after it and refill any card they
  drop).
- Rejected: a separate re-ranking pass after the gates (duplicates the cap/dedup/budget logic and
  cannot refill); widening `mix_window` to the whole list (pads a gender with whatever retrieval put
  next, which the existing `mix_window` rule was written to avoid, and with no floor surfaces jewellery
  and accessories);
  asking the LLM reranker to balance genders (non-deterministic, costs tokens, cannot be tested
  offline); splitting retrieval into two gendered searches (doubles retrieval latency, and the
  Women / Men refine control already offers the gendered view).
- Pulled cards are placed just after the other gender's card of the same ordinal, not at their raw
  rank: at raw rank they sat behind every unisex card in the window and the alternation starved the
  other gender (found on "formal shirt for work": M U U U W instead of M W M U M).

**Floor.** 0.30 is a conservative choice, not a fitted optimum. Sensitivity over the 36 queries
(`measure_before_after.txt`): 0.20 gives one more both-gender query with 2+ of each (19/22 vs 18/22,
and puts a second woman into "Haldi kurta set"); 0.50 and above stop pulling most of the cards.
At 0.30 "Haldi kurta set" still shows 4 men and 1 woman: the pool's other women's kurta sets are
black (removed by the existing haldi colour gate) or score below the floor. The knob is
`MIX_FLOOR_RATIO` in `src/agents/search_postprocess.py`.

**Floor decision (architect, recorded 2026-12-17): `MIX_FLOOR_RATIO` stays 0.30.** The 0.20 variant was measured
on branch `fix/gender-mix-floor` (commit 0e40ec3) and not adopted; its code change (f8ab8af) is not in
this repo. Re-measured on the 22 both-gender queries of the 36 (`reports/gender-mix/floor/sweep.txt`,
ENCODER_BACKEND=torch, LLM stubbed so the reranker falls back to retrieval order):

| floor | queries with >=2 of each gender (n=22) | mean minority-gender cards (n=36) |
|---|---|---|
| GENDER_MIX=0 | 14/22 | 0.83 |
| 0.30 (kept) | 18/22 | 1.06 |
| 0.25 | 18/22 | 1.08 |
| 0.20 | 19/22 | 1.11 |

- nDCG@5 0.7682 and P@5 0.8341 on the 100 strict-gold queries are identical at GENDER_MIX=0, 0.30 and
  0.20 (paired diff +0.0000, CI95 [0.0000, 0.0000], n=100; `reports/gender-mix/floor/strict_ab.txt`).
  This is uninformative, not reassuring: all 100 queries state a gender, so Part B cannot change them.
- Relevance was therefore hand-checked on 66 gender-free queries (the 36 + 30 more;
  `reports/gender-mix/floor/run_output.txt`): 0.20 and 0.30 differ on 3 queries, by 1 card each. The
  0.20 cards are a women's mustard kurta set on "Haldi kurta set" and a women's sleeveless cotton shirt
  on "casual shirt under Rs 1,000" (both on-topic), and a men's printed formal shirt on "analog watch"
  (clearly irrelevant; 0.30 shows a watch bracelet there). So 0.20 would add one clearly irrelevant
  pulled card over 66 queries, for one more both-gender query (19/22 vs 18/22).
- The hand relevance judgements come from the source branch; no consensus label is recorded for them.

**Kill switch.** `GENDER_MIX=0` (also `false`/`off`/`no`), read on every search.

## Known side effects (independent verifier, 2026-12-06, head 29a0e96)

- **Part A also shifts the candidate pool.** The mask is pushed into the dense and BM25 fetches,
  so rows that were only there because conflict rows occupied the window can swap in or out of a
  gendered search even when no row is excluded (e.g. `women accessories`: 3 non-conflicting cards
  leave the top 50 and 3 enter; `kurta for women` top 5 changes one card). The swaps are lateral:
  the 100-query A/B shows nDCG@5 -0.0013 (CI95 -0.0039..0.0000).
- **Part B's relative floor** (0.30 x best RRF) admits unrelated cards on junk queries (empty,
  non-Latin or injection-style strings). They already returned garbage before this change.
- **Sukkhi dual-marketed earrings**: 1 listing mainly for women ("... for Women & Girls |Jewellery
  for Men & Boys") is hidden from women's search (1 false exclusion of 112 rows).
- Within-gender order can invert only when scores are None or non-monotone (18 of 20,000 fuzzed
  lists with 5% None scores; 0 with monotone scores).

## Rollback

Set `GENDER_TEXT_CONFLICT=0` and/or `GENDER_MIX=0` on the Cloud Run service (env change, no
rebuild). Both default on. Reverting the PR restores master exactly.

## Measured numbers

Provenance: see the PR body for the commit SHA. All runs use `ENCODER_BACKEND=torch`, the local
index read-only, seed 42, no LLM.

| Gate | Result | Artifact |
|---|---|---|
| nDCG@5, strict gold, A/B of part A (n=100 queries, all state a gender; 7 top-5 lists changed) | 0.7696 -> 0.7682, paired diff -0.0013, bootstrap CI95 [-0.0039, +0.0000] (guard >= -0.01: pass); P@5 0.8344 -> 0.8341 | `ab_text_conflict.txt` |
| Strict-gold P@5 (`eval_strict.py --mode pipeline`, n=100 queries) | before 0.834 (378/453, 0 unlabeled), after 0.834 (377/452, 1 unlabeled) (gate: >= 0.70, <= 3 unlabeled: pass) | `strict_eval_before.txt/json`, `strict_eval_after.txt/json` |
| Gender mix of top 5, 36 gender-free queries (22 have both genders in the pool) | queries with >= 2 of each gender: 14/22 -> 18/22; mean minority-gender cards 0.83 -> 1.06 (all 36); top 5 changed on 6/36; gendered queries unchanged by part B (10/10) | `measure_before_after.txt` |
| Latency | `select_results` +0.13 ms mean (0.092 -> 0.222 ms, 20 cards); `retriever.search` delta within run-to-run noise (-9 to +8 ms on a 220-650 ms call, paired runs in `latency.txt`); index-load mask build ~600-700 ms once | `latency.txt`, `measure_before_after.txt` |

One new unlabeled strict-gold item surfaced by part A (for the blind panel, not labelled here):
`multi_008` 'wine anarkali kurta for reception under 8000' rank 5, article 8522336043158, libas,
"Burgundy Printed Silk Blend Straight Kurta", Rs 649, women, kurta.

Limits, stated plainly:
- Part B is measured with the LLM reranker replaced by its retrieval-order fallback. The live
  model's 8 picks decide how thin a gender is in the window, so live counts can differ from these.
- The strict-gold mirror (`eval_strict._retrieve_pipeline`) has no result-selection step and every
  strict-gold query states a gender, so those numbers measure part A only.
- Women's supply is thin for some asks (formal/office wear under Rs 1,500; Haldi kurta sets): where no
  qualifying woman's card exists, or the gates remove it, the list stays men-heavy by design.
