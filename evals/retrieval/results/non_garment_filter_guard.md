# Non-garment filter: offline guard result (rules: docs/search-non-garment-filter.md)

Measured 2026-11-30. Baseline = origin/master 54fdd97; change = the commit that adds this file.
No network, no Groq/LLM calls (variant C rep-1 replies replayed from the eval cache).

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

Gate A4 (paired difference >= -0.03, mean cards not lower by > 0.1): PASS.

Drop rate (distinct pool items the classifier flags):

| corpus | queries | pool items | flagged | queries with >= 1 flagged |
|---|---|---|---|---|
| 60 stage-2 pools (wt-work evals/retrieval/candidates_master) | 60 | 910 | 1 (fizzygoblet "You are Special : Gift Card", q10, not in the shown top-5) | 1 |
| 8 landing-chip pools (evals/fixtures/rerank_chip_pools) | 8 | 122 | 2 (the two incident ishhaara boxes, both in chip07 "lehenga for sangeet") | 1 |

chip07 shown cards (retrieval order, no model replies): before = 4 lehengas + "Trousseau Trunk Or
Lehenga Box"; after = 5 real lehengas (the box is dropped and backfilled).

False positives: 0. Classifier run over the local unified catalogue (112,425 rows, all
stores, read-only; data/processed/unified/catalogue.parquet, no `category` column): 272 rows = 267 distinct titles flagged, all read by hand, all non-garments
(bangle/jewellery/shagun/cash boxes, trunk boxes, saree/lehenga/shirt organisers, baskets, cushion
covers, idols, perfumes/face packs, gift cards/gift wrap, platters, phone and chooda covers). 828
distinct kept titles that carry a risk token (box, boxy, trunk, gift, hamper, organiser, storage,
cover, bottle, ...) include "Box Fit"/"Boxy"/"Box Pleated" garments and "Box Clutch" bags; none is
flagged. Checked-in fixtures: 395 distinct titles, only the two incident rows flagged
(`tests/test_non_garment_filter.py::TestClassifier::test_checked_in_chip_pools_flag_only_the_incident_titles`).
