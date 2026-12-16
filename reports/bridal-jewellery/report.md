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


## Cost of the extra pool (measured at 05af913, local index, warm, 29 timed wedding_guest looks per arm after 1 discarded)

| round | bonus 0 (pool off) | bonus on |
|---|---|---|
| 1 (off then on) | p50 1023, p95 1126, max 1141 ms | p50 2052, p95 2266, max 3410 ms |
| 2 (on then off) | p50 1313, p95 1705, max 1719 ms | p50 2070, p95 3529, max 3717 ms |

The 4 extra sequential searches roughly double compose time for these looks (p50 +0.75 to +1.0 s), far above 150 ms. Budgeted looks use joint selection, which has a wall budget: over the 36-cell budget grid it fell back to greedy in 4 and 7 cells (two runs) with the pool on, 0 and 0 with it off. Grid result is unchanged (30/36 cells with >=3 cards, 0/36 over budget). Candidates for batching: run the 4 searches in a thread pool, memoise them per (query, filters) across anchors (the joint path already memoises), or cut to 2 queries (necklace set, earrings plus tikka).

## Scope of the bonus

Women's looks only (`gender == "women"`), `ethnic_one_piece` anchors, occasions in `_FORMAL_ETHNIC_OCCASIONS`;
never for men's items or kids' items. Measured here: wedding_guest, sangeet, reception.
