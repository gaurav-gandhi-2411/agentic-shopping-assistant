# Catalogue hygiene 2: kids "Child", dupatta-typed suits, gender labels, voylla rakhi bundles

All four act on the SERVED index at load (no rebuild) and on the build path where one exists.
Evidence (counts, full lists, samples): `reports/catalogue-hygiene-2/`.

| Change | Where | Kill switch (read per search) |
|---|---|---|
| `Child` / `Children` is a kids marker | `cleaning._KIDS_MARKER_RE` (retrieval mask, graph.py strip, composer gate) | none (kids exclusion is unconditional by design) |
| Dupatta-typed full suits re-typed to their garment type | `hygiene.retype_dupatta`, applied in `HybridRetriever.__init__`; `derive_category` covers the same shapes at build time | `HYGIENE_RETYPE=0` |
| Gender label corrected by the leading-word rule | `refresh/gender_hygiene.resolve_gender` (the R3 builder's rule, unchanged), applied via `resolve_gender_frame` at index load | `HYGIENE_GENDER_FIX=0` |
| voylla rakhi + mug/bottle bundles excluded | `fashion_allowlist.yaml` `bundle_vetoes` (Amendment 5 in `docs/fashion-allowlist.md`) | `NON_FASHION_FILTER=0` |

Re-typing: only rows typed `dupatta` qualify. A title is a full suit when the text BEFORE its
dupatta word (and before a qualifier: `for`, `matching`, `matched`, `featuring`, `paired`,
`to match|go|pair`) holds a garment word (kurta, suit, salwar, lehenga, sharara, ...), or it opens
`Set of N`, or `derive_category` finds a garment head ("Straight Suit Set With Dupatta"). The new
`product_type_name` is the catalogue's own vocabulary (`suits`, `kurta`, `anarkali`, `sharara`,
`lehenga`, `sherwani`, `indowestern`, `dress`, `coord`); `facets["product_type_name"]` is kept in
step so result cards and facet filters agree. A standalone dupatta ("Banarasi Silk Dupatta",
"Black Dupatta for Sherwani") is never re-typed.

Load events (one JSON log line each): `hygiene_retype_scan` (re-typed per store, ms),
`hygiene_gender_scan` (changed per store and per direction, ms), existing `nonfashion_index_scan`.
The allowlist scan runs on the ORIGINAL product types, before the re-type, so its census is
unaffected by `HYGIENE_RETYPE`.

## Strict-gold labels added for items this change surfaced

The strict-gold CI gate (`--max-unlabeled 3`) failed with 9 unlabeled top-5 items once the gender fix
let different rows into the top 5. The 10 items (9 in CI, plus one that only a local run showed) were
labelled by a blind two-family panel (a Claude subagent and gpt-oss-120b, 2026-12-06) from the
packet of query, rubric and item facts only; 9 of 10 agreed, and the one disagreement
(`occ_bridal_002`, "Antique Jadau Bridal Combo": Claude true, 120b false) defaults to irrelevant.
They were labelled AFTER being surfaced, so this is a fix-confirmation labelling, not an
independent sample. Result: 4 relevant, 6 irrelevant; the labels are in
`eval/fixtures/strict_gold_labels.yaml` with the same note in its header.
`--list-unlabeled` (non-gating) on `scripts/eval_strict.py` / `scripts/eval_gate.py` prints the
unlabeled items so a CI log shows which ones the gate counted.
