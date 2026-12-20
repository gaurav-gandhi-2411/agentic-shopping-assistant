# Bridal jewellery in the accessory slot (2026-12-17, revised after verifier review)

Measured with `scripts/bridal_jewellery_hit_rate.py` on the local unified index (public view, no LLM,
`ENCODER_BACKEND=torch`), on the working tree on top of dc94410 (code in the follow-up commit). Raw rows: `hit_rate.json`.

"Bridal jewellery" is the composer's own narrow definition, `composer.bridal_jewellery_family`:
necklace / choker / haar / necklace set, earrings / jhumka / chandbali, maang tikka / matha patti / passa,
bangles / kada / chooda, nath / nose ring. Hair ornaments (jada, billa, hair accessory), belts, brooches,
cufflinks, key rings, anklets, and hamper / gift / kit / box / organiser listings never count and never get
the bonus. (The first draft counted a broad family and 6/30 picks were a "Jada Billa / Hair Accessory".)

## Result: n = 30 looks per occasion (same 30 public women's lehenga/saree/anarkali anchors, random_state=42)

| occasion | arm | slot filled | bridal jewellery | families | distinct pieces | top store |
|---|---|---|---|---|---|---|
| wedding_guest | before (bonus 0) | 30/30 | 0/30 | none | 8 | tjori 24/30 |
| wedding_guest | after (bonus 0.2 + spread + family pool) | 30/30 | 30/30 | necklace 13, maang tikka 11, earrings 6 | 17 | voylla 15/30 |
| sangeet | before | 30/30 | 0/30 | none | 8 | tjori 24/30 |
| sangeet | after | 30/30 | 30/30 | necklace 13, maang tikka 11, earrings 5, bangles 1 | 16 | voylla 8/30 |
| reception | before | 30/30 | 0/30 | none | 1 | voylla 30/30 |
| reception | after | 30/30 | 30/30 | necklace 9, maang tikka 15, earrings 6 | 13 | voylla 15/30 |

Bonus only (previous commit c011783, same n=30 seeds): distinct pieces 4 / 3 / 1 and voylla 28/30, 28/30, 30/30 for wedding_guest / sangeet / reception. Targets set by the coordinator for the variety fix: jewellery 30/30, distinct >= 10, top store <= 50%: all met (wedding_guest sits exactly at 15/30 = 50%).

## Root cause

The 0/30 was not a missing-pool problem (the 2026-07-19 per-family split already puts jewellery in the pool; the pool being thin is the separate variety issue below). Over the 30
wedding_guest accessory calls the pooled candidates held 390 jewellery rows of 2,610 (broad word match,
first draft), and 350 of those survived every gate. The slot score is `(0.5*rrf + 0.3*colour + 0.2) * ...`
with rrf of 0.01 to 0.03, so it is decided by `colour_score`; a colour-matched dupatta or clutch won all 30
looks (margin 0.003 to 0.04 in the first 6, inspected by hand; the other 24 not inspected). The fix is
`BRIDAL_JEWELLERY_BONUS` in `composer._score_candidates`.
## Variety: diagnosis and fix

Diagnosis (30 wedding_guest looks, bonus only; scratch script, same seeds): only 8 to 11 bridal-jewellery
candidates passed every gate per look (median 10, min 8), from a median of 4 stores, and it was the same ~10
for every anchor because a single jewellery sub-query feeds the slot. 206 of 296 candidates have no colour, so
the few coloured voylla pieces out-score the rest on colour_score alone (top score 0.648 vs 0.587 for the best
colourless piece); the top-minus-5th spread was median 0.061 (min 0.001, max 0.091). One necklace won because
the pool was tiny and the colour term, not the anchor, decided the winner.

Fix: (1) the accessory pool of a women's one-piece ethnic look on a formal-ethnic occasion also gets one
sub-query per bridal family (necklace set, earrings/jhumka, maang tikka, bangles/chooda), 4 extra retrieval
calls on those looks only; (2) among bridal-jewellery candidates a stable sha256 hash of (anchor article_id,
piece article_id) adds up to BRIDAL_SPREAD = 0.08, below the colour-clash penalty, so near-tied pieces are
chosen differently per anchor and identically for the same anchor. Gates (budget, gender, kids, vetoes) still
run first and only bridal-jewellery family items get the bonus, so variety never picks a non-family item. No
metal/stone colour heuristic was added; the hand check below did not need one.

### Hand check, first 10 wedding_guest looks (pairing sensible by colour/metal?)

| # | anchor | piece | verdict |
|---|---|---|---|
| 1 | Off White Printed Cotton Blend Saree | voylla Layered Scallop Dual Tone Jhumka Earrings, Antique Elegance | pass |
| 2 | Mustard Tribal Printed Silk Blend Saree | voylla Queens of Rajasthan Siaara Maang Tikka | pass |
| 3 | Gold Embellished Nylon Saree | southtemplejewellery Divine Grace Antique Maang Tikka | pass |
| 4 | Lavender Embellished Silk Blend Saree | mortantra Multicolor Gold Plated Contemporary Necklace Set | pass |
| 5 | Red Embroidered Silk Blend Saree | voylla Bagh E Fiza Pastel Jhumka Layered Earrings | FAIL: pastel colour story on a red bridal anchor (judged from the title only) |
| 6 | Bottle Green Floral Embroidered Saree | 5-elements Emerald Flare (typed Earring, emerald-green enamel with pearls and kundan) | pass |
| 7 | Pink Embellished Silk Blend Saree | mortantra Victorian Necklace with Kundan | pass |
| 8 | Green Printed Silk Blend Saree | southtemplejewellery Ethnic Elegance Temple Necklace Set | pass |
| 9 | Green Printed Silk Blend Saree | thejewelbox Rose Gold Five Star Green Stone Pendant Necklace | pass (pendant is lighter than a bridal haar) |
| 10 | Burgundy Woven Design Silk Blend Saree | ishhaara Kundan Jadau Maang Tikka | pass |

9/10 pass, 1/10 fail. Single rater (me), judged from titles and the one product description I read (#6), no
images; not a consensus label. The remaining follow-up is a colour/metal coherence term for pieces whose
title names a colour.


## Cost of the extra pool and the cache that removes it (local index, warm; 29 timed wedding_guest looks per arm after 1 discarded)

Uncached (05af913): bonus 0 p50 1023 / p95 1126 / max 1141 ms vs bonus on p50 2052 / p95 2266 / max 3410 ms (round 1);
1313 / 1705 / 1719 vs 2070 / 3529 / 3717 (round 2, reversed order). Joint selection fell back to greedy on its wall
budget in 4 and 7 of 36 grid cells (0 and 0 at bonus 0).

Fix: the 4 fixed pool queries go through `_cached_pool_search`: a bounded LRU (256 entries) per retriever object
(WeakKeyDictionary, so a new index is a miss and the old index is not kept alive), keyed by query, top_k, the
filters, and the public-store view; hits return fresh copies. The pool queries use the gender filter only (no
price_max), so budgeted looks hit the same cache entries; the budget gate still filters each candidate. They stay
sequential on a miss: HybridRetriever.search mutates instance state (`_sync_hygiene`), so thread-safety is not
established and I did not add a thread pool.

After (both orders, n=29 each, same method):

| round | bonus 0 | bonus on (warm) |
|---|---|---|
| 1 (off then on) | p50 929, p95 1789, max 1816 ms | p50 953, p95 1168, max 1202 ms |
| 2 (on then off) | p50 936, p95 1091, max 1111 ms | p50 998, p95 1822, max 1835 ms |

Warm p50 delta is +24 and +62 ms. The p95 deltas (-621 and +731 ms) are dominated by single outlier looks on this
machine (the bonus-0 arm shows p95 1789 in round 1), so p95 is inconclusive at n=29 rather than met or missed;
the p50 is stable and within 150 ms. Cold first look (cache empty, includes first-call warm-up): 4316 ms, once per
process and per distinct gender filter. Joint-to-greedy fallbacks over the 36-cell grid: cold (the first pool queries miss) 1 to 3 per cold-process grid run on this machine (my runs saw 1 and 1, the reviewer 1 and >=3); warm 0 (0 at bonus 0). The earlier "0 fallbacks with the cache" wording did not reproduce cold and is withdrawn.
Grid: 30/36 cells with >=3 cards, 0/36 over budget. (An intermediate run with the cache but price_max still in the pool key gave 29/36 on the shipped arm, from cold-cache fallbacks in budgeted cells; that is why the pool queries became budget-independent.) Hit-rate table above re-run at this code: unchanged.

## Scope of the bonus

Women's looks only (`gender == "women"`), `ethnic_one_piece` anchors, occasions in `_FORMAL_ETHNIC_OCCASIONS`;
never for men's items or kids' items. Measured here: wedding_guest, sangeet, reception.
