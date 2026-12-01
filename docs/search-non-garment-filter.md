# Search: drop non-garment items (boxes, trunks, organisers, gift cards, ...) at query time

Pre-registered 2026-11-30, BEFORE any code change. Base: origin/master 54fdd97 (includes #145).

## Incident

Prod revision asa-stylist-api-00060-gif, 2 passes on 2026-11-30: "lehenga for sangeet" returned 5
cards, two of them not clothing (store ishhaara, "Trousseau Trunk Or Lehenga Box" INR 18000 and
"Brocade Lehenga Box" INR 21200, gender women, product_type lehenga). On 2026-11-26 (before #145)
the same chip returned 5 real lehengas.

## Root cause (verified, see PR body for the numbers)

* The non-fashion classifier already exists: `src/catalogue/hygiene.py::derive_category` (Wave 1b
  V3 R1, #130). It classifies both rows as `non_fashion` (title head noun "box").
* It runs only at BUILD time: `scripts/build_unified_index.py:261` (`apply_hygiene`). Nothing under
  `src/` (retrieval, search_postprocess, outfit composer) calls it. The deployed index was built
  before #130, so it still holds the rows (the local unified catalogue has no `category` column
  and holds 272 non-fashion rows of 112,425 = 267 distinct titles, mostly ishhaara/tjori/voylla/virgio).
* #145 (per-store cap 3, wider candidate pool, dedupe) makes the next candidates behind capped
  5-elements/tjori cards surface, and those include the boxes. That is why the symptom appeared
  after #145, not because #145 added them.

## Change (design)

ONE shared function in `src/catalogue/hygiene.py` (reusing `derive_category`, no new lexicon):
`is_non_fashion_item(product_type, title)` and a vectorised `non_fashion_mask(df)`.
Applied at query time at:
1. `HybridRetriever` (src/retrieval/hybrid_search.py): precomputed once in `__init__` like the
   kids mask and AND-ed into the exclusion mask, i.e. before the fetch window is filled. Every
   search path (plain search, outfit looks, more_options, chips) goes through this retriever.
2. `search_postprocess.select_results`: rejects `non_fashion` candidates before the per-store cap
   counts them and backfills from deeper candidates (defence in depth for pools that did not come
   from the retriever; cheap).
Kill switch: env `NON_FASHION_FILTER=0` (default on). When the rebuilt index (with a `category`
column) is live the retriever uses that column and the query-time derivation is not needed.
Logging: structured event `nonfashion_dropped` {count, stores} per query.
A merchant-typed hamper stays searchable (derive_category returns accessory for it, unchanged).

## Acceptance rules (all must hold)

A1. False positives: 0 of the garment-title corpus flagged. Corpus = every distinct title in the
    local catalogue (all stores, `data/processed/*/catalogue.parquet`, read-only) that the
    classifier does not flag but that contains a risk token (box, boxy, trunk(s), gift, hamper,
    organiser, storage, cover, bottle, ...; 828 distinct titles, measured on the local unified
    catalogue, includes "Box Fit", "Boxy", "Box Pleated" garments and "Box Clutch" bags), PLUS
    every title the classifier DOES flag (267 distinct) read by hand: none may be a garment.
A2. Recall: 100% of a non-garment corpus flagged = the two incident titles verbatim + >= 15
    invented realistic titles (bangle box, trunk box, saree organiser, shagun cash box, gift card,
    cushion cover, idol, perfume, ...). Frozen in tests/test_non_garment_filter.py.
A3. Incident regression: a "lehenga for sangeet" pool containing the two ishhaara rows verbatim
    returns neither, and still returns >= 4 cards when >= 4 garments are deeper in the pool.
A4. Offline guard: `python evals/retrieval/plain_search_guard.py` on the 60 stage-2 pools (53 with a
    defined nDCG@5; pools: wt-work evals/retrieval/candidates_master q01..q60, run dir
    reports/wave1b/v4e, replayed variant C rep-1, zero live calls). Baseline at 54fdd97:
    mean nDCG@5 of the post-processed top-5 = 0.834083 (n=53). Gate: paired mean(new_with_filter -
    baseline) >= -0.03 (point estimate; paired bootstrap 10,000 resamples seed 42 CI reported),
    and mean cards shown per query not lower than baseline by more than 0.1. Also reported: the
    drop rate (pool items flagged / queries with >= 1 flagged item) on the 60 pools and the 8
    landing-chip pools.
A5. Mutation checks (each must make a named test fail): remove the filter; widen the lexicon so a
    garment ("Box Fit Shirt") is flagged; break the refill (stop backfilling after a drop).
A6. ruff clean, mypy ratchet clean, full test suite green in CI.

## Amendment 1 (2026-11-30, after verifier review of #153; written before the code change)

Verifier findings that change the pre-registered rules:

* A1 was too strong ("0 false positives"). Of the 267 flagged distinct titles, 4 rows are
  accessories, not non-garments: ishhaara "White Zardozi Clutch Box" (type `bag`, INR 7336) and
  three kalapuri woven baskets typed `bag` and sold as totes ("Half Basket with Lid - Nautical
  Compact Tote", "Black & White Half Basket with Lid - Monochrome Modern Tote", "Trendy Picnic
  Half Basket with Lid - Chic Outdoor Tote", INR 1199). They are hidden from every search.
* Rule change (shared classifier, `derive_category`): when the title head is a `box`/`decor`
  noun and the merchant product type itself resolves to `bag`, the product type wins
  (category accessory, garment_type bag), unless the title says packaging-only (organiser, trunk,
  trousseau, storage, empty). Nothing else changes. Gift cards, beauty, idols, gift boxes and
  boxes typed anything other than `bag` are still dropped.
* A1 is re-counted on the same catalogue (before: 272 flagged rows / 267 distinct titles;
  expected after: 268 / 263) and reported as "4 reviewed false positives fixed, none known
  remaining", not as "0 false positives": an exhaustive hand audit of 112k rows is not possible,
  the audit covers the flagged titles and the risk-token kept titles only.
* A2 recall: the 24-title non-garment corpus must still be 24/24. The four titles above are added
  as keep-tests.
* Known false NEGATIVE, deliberately left: "Jewelry Organizer Case For Easy Travelling" (ishhaara)
  is classed jewellery because the trailing word "case" makes `organizer` a modifier under the
  head-noun rule (`_is_tail_ok`). One row; widening the tail rule also changes index builds.
* The CI `eval` job (scripts/eval_gate.py --max-unlabeled 3, min strict P@5 0.70) is part of the
  acceptance. The offline guard replays captured pools through `select_results` only; it does not
  exercise the retriever mask that changes the fetch window, so "nDCG unchanged" there is a
  lower-fidelity statement. The strict gold eval runs the real retriever and is the measurement of
  the retriever effect. Neither threshold is loosened; strict-gold items that the filter's
  different top-5 surfaces are labelled on the existing rubric (single rater, marked pending
  consensus relabel).

## Amendment 2 (2026-11-30, from the CI `eval` job of this PR)

The strict-gold step of `eval_gate.py` passes once the 6 surfaced items are labelled (Batch 11).
The next step, `pytest -m eval_statistical`, then failed on
`test_bridal_wedding_look_has_a_real_shot_at_jewellery` (jewellery wins 0/30). Measured on the
local index with the filter off/on over the same 30 public seeds: off = 2 wins, on = 0 wins, and
both "wins" off were ishhaara "Red Orange Velvet Embroidered Bangle Box" (a box typed jewellery),
so the test passed on master because of the very rows this PR removes. Real jewellery winning the
public bridal accessory slot is 0/30 on master too. Rule: the test counts only non-box items as
jewellery wins and is marked `xfail(strict=True)` with this reason (known composer gap, not fixed
in this PR, which is a search-filter change); strict so it fails loudly when the composer is fixed.
This is a finding that contradicts a prior shipped conclusion (the test's "real shot" claim) and
is reported to the coordinator, not absorbed.

## Part B (gender mix on gender-unspecified chips), diagnosed in the same PR, fixed only if small

Observed: "Haldi kurta set", "Office wear under INR 1,500" show 1 woman of 5. Metric: for a
gender-unspecified chip, number of women's and men's cards in the shown top-5 when the retrieval
pool (and the reranker picks) hold >= 2 relevant candidates of each gender. Target: >= 2 of each.
No change is made to the nDCG guard (A4 stays as written). If the root cause needs more than a
few lines or touches the reranker, it is reported and not fixed here.

## Amendment 3 (2026-12-01, after live gate pass 1 on revision 00063-jup; written before the code)

Observed live: "lehenga for sangeet" still returned ishhaara "Lehenga Box Velvet Maroon" (type
lehenga, INR 14250). The served index scan flagged 268 of 89,407 rows.

Root cause (read from the code, to be confirmed by the tests): in `_last_match`
(src/catalogue/hygiene.py) a non-fashion noun counts as the head only when it ENDS the title
phrase (`_is_tail_ok`: only size/count/1-2 character words may follow). In "Lehenga Box Velvet
Maroon" the words "Velvet Maroon" follow "Box", so `box` is treated as a modifier and the last
lexicon word is `lehenga` (garment). Same for "Ishhaara Gift Box - Large/Small".

Survey (local catalogue data/processed/unified/catalogue.parquet, 112,425 rows, read-only):
the rows still unflagged whose title carries box/trunk/hamper/organiser/case/chest/tray/basket/
gift/kit/pouch/storage tokens were listed and stratified by store and product type (460 distinct
titles in the container-word family plus 833 gift/wrap/bag titles, read by hand). The non-garments
among them that are box variants: "Lehenga Box Velvet Maroon", "Ishhaara Gift Box - Large",
"Ishhaara Gift Box - Small". Also non-garment but not box variants: "Packing Tray For Lehangas",
"Jewelry Organizer Case For Easy Travelling" (the known false negative). Everything else in the
family is a garment, bag, clutch, jewellery or a merchant-typed hamper (kept by design).

Rule change (shared classifier, `hygiene.py`):
1. For the `box` and `gift_box` lexicon groups only, a non-fashion noun is still the head when
   every following word is a colour, size or material descriptor (red, maroon, velvet, large, ...)
   or a SKU-like word as before. Not extended to other groups (decor/beauty), because "Bottle
   Green" and "Cushion Cover Red" show those nouns double as colour modifiers.
2. `case` is a SKU-like tail word (fixes "Jewelry Organizer Case").
3. `tray`/`trays` join the `box` group ("Packing Tray For Lehangas").
Explicitly NOT changed, reported only: phone cases/pouches, ishhaara gift items (bouquets,
magnets, rakhi gift combos), "Travel Kit", "Bridal Kit", merchant-typed hampers.

Acceptance (all must hold; numbers are re-measured and reported in the PR body):
* B1 recall: 100% of a corpus that includes "Lehenga Box Velvet Maroon" verbatim and the other box
  variants found by the survey and invented ones ("Saree Box Maroon", "Bangle Box Velvet Red
  Large", "Gift Box - Medium", "Jewellery Box Brocade", "Lehenga Trunk Box Golden", ...), plus the
  24-title Amendment-1 corpus, is flagged (>= 40 titles in total).
* B2 false positives: 0 of the hand-read keep list flagged: all "Box Pleated", "Boxy", "Box Fit",
  "Box Print", "Box Clutch", "Box Sling", "Box Chain", "Box Necklace", "Box Anklets", "Box Set"
  (jewellery), "Box Shaped" jewellery rows, "Men Trunks" swimwear, "Gilded Trousseau Achkan",
  "Trunk Necklace Set", merchant-typed hampers and the Amendment-1 keep list, plus a catalogue
  diff: every title newly flagged versus the current classifier is listed and hand-read, and each
  must be a non-garment.
* B3 offline guard: paired nDCG@5 difference >= -0.03 on the 60 pools (n=53), cards shown not lower
  by more than 0.1; the `eval_gate.py` strict-gold step passes with unlabeled <= 3 (new unlabeled
  items, if any, are labelled single-rater and disclosed, thresholds untouched).
* B4 mutation checks: remove the descriptor rule; widen the descriptor set so that "Box Fit
  Shirt"/"Box Pleated Top" are flagged; revert `case`/`tray`: named tests fail each time.
* B5 kill switch NON_FASHION_FILTER=0 unchanged; rollback revision asa-stylist-api-00063-jup.
