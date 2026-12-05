# Non-garment filter: offline guard result (rules: docs/search-non-garment-filter.md)

Measured 2026-11-30. Baseline = origin/master 54fdd97. No network, no Groq/LLM calls (variant C
rep-1 replies replayed from the eval cache).

## What each measurement can and cannot show

* The offline guard (below, first table) replays captured pools through `select_results` only. It
  does NOT exercise the retriever mask, which is what changes the fetch window in production, so
  "nDCG unchanged" there is a lower-fidelity statement about the post-processing layer.
* The effect of the retriever mask is measured by the strict gold eval (`eval_gate.py`, real
  retriever, second table) and, after deploy, by the live check.

## Offline guard (post-processing layer only)

Commands (the guard writes to a scratch dir so the committed plain_search_guard_cap3.* are untouched):

    python evals/retrieval/plain_search_guard.py --out <scratch>/base --json-dir <scratch>/base   # on 54fdd97
    python evals/retrieval/plain_search_guard.py --out <scratch>/new  --json-dir <scratch>/new    # with the filter

| quantity | baseline 54fdd97 | with filter |
|---|---|---|
| pools / defined nDCG@5 | 60 / 53 | 60 / 53 |
| mean nDCG@5 of the post-processed top-5 (n=53) | 0.8340828 | 0.8340828 |
| paired mean difference (new - baseline), n=53 | | 0.0000 (bootstrap 95% CI [0.0000, 0.0000], 10,000 resamples, seed 42) |
| max abs per-query difference | | 0.0000 |
| queries whose top-5 changed | | 0 of 60 |
| cards shown, total over 60 pools | 268 | 268 (mean 4.47 per query both) |

Gate A4 (paired difference >= -0.03, mean cards not lower by > 0.1): PASS (for this layer).

Drop rate (distinct pool items the classifier flags):

| corpus | queries | pool items | flagged | queries with >= 1 flagged |
|---|---|---|---|---|
| 60 stage-2 pools (wt-work evals/retrieval/candidates_master) | 60 | 910 | 1 (fizzygoblet "You are Special : Gift Card", q10, not in the shown top-5) | 1 |
| 8 landing-chip pools (evals/fixtures/rerank_chip_pools) | 8 | 122 | 2 (the two incident ishhaara boxes, both in chip07 "lehenga for sangeet") | 1 |

chip07 shown cards (retrieval order, no model replies): before = 4 lehengas + "Trousseau Trunk Or
Lehenga Box"; after = 5 real lehengas (the box is dropped and backfilled).

## Strict gold eval (real retriever; `scripts/eval_gate.py` runs it with --max-unlabeled 3, min P@5 0.70)

CI run 46451835474 (index downloaded from gs://asa-demo-indices-stylemaitri-prod/unified):

| | scored | unlabeled | strict P@5 |
|---|---|---|---|
| master 54fdd97 | 451 | 2 | 0.834 |
| this PR, before labels | 446 | 7 (gate FAIL, > 3) | 0.839 |

Local replication, same code toggled by `NON_FASHION_FILTER` (local copy of data/processed/unified,
index files dated 2026-07-24, so it differs from the CI index by about one item; script:
eval_strict `_retrieve_pipeline` per gold query, top-5, same labels file):

| | scored | relevant | unlabeled | strict P@5 |
|---|---|---|---|---|
| filter off, labels before this PR | 452 | 377 | 1 | 0.8341 |
| filter on, labels before this PR | 447 | 375 | 6 | 0.8389 |
| filter off, labels after Batch 11 | 453 | 378 | 0 | 0.8344 |
| filter on, labels after Batch 11 | 453 | 379 | 0 | 0.8366 |

Which items moved (filter on vs off, local): gold_017 and occ_adv_004 lose the box/trunk rows
(both labelled `type-confusion` miss in the existing gold), gold_003, gold_004 and occ_anniversary_001
swap one libas/virgio item each because removing flagged rows from the fetch window shifts the RRF
order. The 6 newly surfaced unlabeled items were labelled in Batch 11 (single rater, hand-labelled on
the rubric, pending consensus relabel; see the header of that batch in
eval/fixtures/strict_gold_labels.yaml). 2 of the 6 are labelled misses.

## False positives and recall (classifier, after Amendment 1)

Classifier run over the local unified catalogue (112,425 rows, all stores, read-only;
data/processed/unified/catalogue.parquet, no `category` column):

* before Amendment 1: 272 rows / 267 distinct titles flagged; the verifier found 4 false positives
  (ishhaara "White Zardozi Clutch Box" typed bag, and 3 kalapuri woven baskets typed bag and sold
  as totes).
* after Amendment 1 (a bag-typed row with a box/basket head is an accessory unless the title says
  organiser/trunk/trousseau/storage/empty): 268 rows / 263 distinct titles flagged. The 263 were
  re-read by hand as the delta of the earlier 267-title read (the 4 removed are exactly the 4
  verifier-found rows); all remaining are non-garments (bangle/jewellery/shagun/cash boxes, trunk
  boxes, saree/lehenga/shirt organisers, baskets typed other than bag, cushion covers, idols,
  perfumes/face packs, gift cards/gift wrap, platters, phone and chooda covers).
* This is "4 reviewed false positives fixed, none known remaining", not a proof of zero: the audit
  covers the flagged titles and 828 distinct kept titles carrying a risk token (box, boxy, trunk,
  gift, hamper, organiser, storage, cover, bottle, ...), which include "Box Fit"/"Boxy"/"Box
  Pleated" garments and "Box Clutch" bags; none of those is flagged. Checked-in fixtures: 395
  distinct titles, only the two incident rows flagged
  (`tests/test_non_garment_filter.py::TestClassifier::test_checked_in_chip_pools_flag_only_the_incident_titles`).
* Known false negative left on purpose: ishhaara "Jewelry Organizer Case For Easy Travelling" is
  classed jewellery (trailing "case" makes `organizer` a modifier under the head-noun rule).
* Recall: 24 of 24 titles in the non-garment corpus flagged (tests/test_non_garment_filter.py).
* Cost: the retriever mask takes 1.3 to 2.6 s on the 112,425-row catalogue (measured: 1.26 s warm
  here, 2.4 s on the first run; verifier measured 2.6 s at snapshot load).

## Amendment 3 (2026-12-01): box variants the head-noun rule missed

Rules: docs/search-non-garment-filter.md, Amendment 3 (pre-registered in aeb2870 before the code).
Measured with the old classifier (origin/master aafdc7b) and the new one over the same local
catalogue (112,425 rows, read-only):

| | flagged rows | distinct titles |
|---|---|---|
| master aafdc7b (#153) | 268 | 263 |
| this change | 273 | 268 |

Every old flag is kept (the new set is a superset). Exactly 5 titles are newly flagged, all
ishhaara, all non-garments: "Lehenga Box Velvet Maroon" (lehenga, 14250), "Ishhaara Gift Box -
Large" (200), "Ishhaara Gift Box - Small" (150), "Packing Tray For Lehangas" (1550),
"Jewelry Organizer Case For Easy Travelling" (499).

Offline guard (60 pools, 53 defined): mean nDCG@5 0.8340828 on 54fdd97, on the #153 filter and on
this change; paired diff 0.0000 (CI [0.0000, 0.0000], n=53), 0 of 60 top-5s changed, cards 268 vs
268. chip07 now drops all three box rows (3 of 122 chip pool items flagged, was 2). The 60 pools
still flag 1 of 910 items (a gift card).

Strict gold, local replication (filter on): 453 scored, 379 relevant, 0 unlabeled, P@5 0.8366 for
both the #153 code and this change, so no new labels were needed (filter off: 453 / 378 / 0 /
0.8344).

Survey of the still-unflagged rows with container-word tokens (report only, not changed): phone
cases and phone pouches (13 + 4 ishhaara rows), ishhaara gift items typed Fashion (flower bouquets,
fridge magnets, rakhi gift combos, "Five Senses Gift"), "Customised Travel Kit", "Banarasi Bridal
Kit", merchant-typed hampers (kept by design), "Rose box Gift".
