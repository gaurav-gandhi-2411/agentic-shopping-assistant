# Public claims audit

Revision 2, 2026-12-01 (applies GG decisions of 2026-12-01 to revision 1).
Base: `origin/master` ad17f47 (file:line and "Current text" refer to that commit, i.e. before this PR's
edits; "Proposed text" is what this PR ships). Rows marked **R2** changed under the 2026-12-01 decisions.
Scope swept: `README.md`, `BRANDS.md`, `spaces/README.md`, `.portfolio/metrics.json`,
`frontend/lib/copy.ts`, `frontend/lib/site.ts`, `frontend/app/layout.tsx` metadata,
`frontend/app/opengraph-image.tsx`, `frontend/app/pdp-demo/**` (greps for digits, `%`, `K`,
"free", "accura", "stores", "F1", "fastest/best/instant" in `frontend/app` and
`frontend/components`; `DEMO.md` greps found no public metric claims). Not swept: git history,
GitHub Settings, Vercel project settings, live-site runtime strings produced by the API,
`DEPLOY.md` (note: `DEPLOY.md:178,242` still name the retired project `iconic-reactor-496423-m4`).
No model or eval was re-run; every verdict is from tracked artifacts, code, or the dated read-only
measurements below.

Sources (commit SHAs are the last commit touching the artifact at ad17f47 unless stated):
`db4a6ed` (reports/final_scorecard_2026-07-12.txt, reports/soldout_filter_fix_2026-07-12.txt),
`b7bb2c2` (reports/performance-baseline-2026-07-12.md), `51f57f2` (config.yaml),
`a53fbfd` (frontend/package.json), `02ed107` (.portfolio/metrics.json),
`62d77bb` (reports/rerank_gate_2026-11-26/gate_live.md),
`760030b` (reports/served_index_2026-12-01.md, added by this PR: dated read-only measurement of the
live service).

## Store counts: no manifest exists for the served index

The live revision `asa-stylist-api-00060-gif` (100 % traffic, 2026-12-01) is not pinned
(no `INDEX_BUILD_ID`; `gs://asa-demo-indices-stylemaitri-prod/builds/` is empty) and serves the legacy
flat layout, which has no `build_manifest.json` (`/readyz`: `legacy (no manifest)`). Per-store counts
were therefore derived from the served `catalogue.parquet` (uploaded 2026-08-13) filtered with the
registry's `is_public`; the total (89,407) equals the live `/readyz` `items_served`. Details and the
38-store table: `reports/served_index_2026-12-01.md`. There is no build id to cite.

Verdict counts (verdict is on the ORIGINAL text at ad17f47): SUPPORTED 14, STALE 6, UNSUPPORTED 11,
CONTRADICTED 7 (total 38). Revision 1 was SUPPORTED 16, STALE 5, UNSUPPORTED 12, CONTRADICTED 5; rows
that moved: 12 (UNSUPPORTED to CONTRADICTED, the served price ranges differ), 32 (SUPPORTED to
CONTRADICTED, live project is `stylemaitri-prod-260813`), 34 (SUPPORTED to STALE, now 89,407 / 38),
and 24/25/31/38 no longer count as open.

| # | Claim | File:line | Current text | Proposed text | Source (artifact @ SHA or dated measurement) | Verdict | Action |
|---|---|---|---|---|---|---|---|
| 1 | Hybrid FAISS + BM25 fused via RRF | README:17 | "Hybrid retrieval (FAISS dense + BM25 sparse, fused via Reciprocal Rank Fusion)" | unchanged | `src/retrieval/hybrid_search.py:627` | SUPPORTED | none |
| 2 | Six tools | README:18 | "six tools: search, compare, filter, outfit-bundle, clarify, respond" | unchanged | `src/agents/tools.py` + graph nodes | SUPPORTED | none |
| 3 | No-hallucination absolute | README:19 | "the agent cannot hallucinate a price, size, or fabric" | "a validator strips sentences ... (a guard, not a guarantee)" | none (absolute claim; only a post-hoc validator exists) | UNSUPPORTED | softened (R1) |
| 4 **R2** | H&M item count | README:37, BRANDS.md | "~20 K" | "local development only (not in the live product)" | no source for 20 K; `src/config/store_registry.py:161` (`hm` dormant); H&M absent from served catalogue (`reports/served_index_2026-12-01.md`) | UNSUPPORTED | count removed, row marked local only (GG decision 5) |
| 5 **R2** | Sample IN items / price range | README:38, BRANDS.md | "500", "₹499-₹4,999" | "200", "₹299-₹4,999" | `scripts/_gen_in_feed.py:1`; `data/samples/in_feed.csv` 200 rows, price_inr min 299 max 4,999 (measured 2026-12-01, `reports/served_index_2026-12-01.md`) | CONTRADICTED | count (R1) and price min (R2) fixed |
| 6 **R2** | Myntra count and range | README:39, BRANDS.md | "14 K", "₹169-₹47,999" | "local development only (not in the live product)", range "n/a" | no source; Myntra rows are non-public and filtered out of the served index (13,009 rows in file, 0 served) | UNSUPPORTED | counts removed, row marked local only (GG decision 5) |
| 7 **R2** | Flipkart count and range | README:40, BRANDS.md | "15 K", "₹99-₹7,799" | "local development only (not in the live product)", range "n/a" | no source; Flipkart non-public (9,081 rows in file, 0 served) | UNSUPPORTED | counts removed, row marked local only (GG decision 5) |
| 8 **R2** | Snitch items | README:41, BRANDS.md | "15 K" | "7,040" | served index 2026-12-01: 7,040 (`reports/served_index_2026-12-01.md` @ 760030b); matches `reports/soldout_filter_fix_2026-07-12.txt:16-20` @ db4a6ed | STALE | edited (R1), source moved to served index (R2) |
| 9 **R2** | Powerlook items | README:42, BRANDS.md | "927" | "963" | served index 2026-12-01: 963 | STALE | edited, re-sourced |
| 10 **R2** | Fashor items | README:43, BRANDS.md | "3.6 K" | "2,343" | served index 2026-12-01: 2,343 | STALE | edited, re-sourced |
| 11 **R2** | Virgio items | README:44, BRANDS.md | "1.8 K" | "1,615" | served index 2026-12-01: 1,615 | STALE | edited, re-sourced |
| 12 **R2** | Price ranges of Snitch/Powerlook/Fashor/Virgio | README:41-44, BRANDS.md | ₹219-5,699 / ₹399-2,599 / ₹499-7,799 / ₹359-6,298 | ₹279-5,699 / ₹399-2,499 / ₹499-7,399 / ₹359-4,999 | served `catalogue.parquet` `price_inr` min/max, public rows, 2026-12-01 (`reports/served_index_2026-12-01.md`) | CONTRADICTED | all four ranges updated (previously flagged) |
| 13 | "free Groq API key ... no credit card" | README:53,72 | "free, no credit card" | "free tier" | `config.yaml:73` @ 51f57f2 ("free-tier quota"); "no credit card" has no source | UNSUPPORTED | "no credit card" removed (R1) |
| 14 | "~30 s" download, "~4 min on CPU" build | README:79-80 | as quoted | removed | none (and stale) | UNSUPPORTED | removed (R1) |
| 15 | "Quick Start (under 10 minutes)" | README:51 | as quoted | "Quick Start" | none | UNSUPPORTED | removed (R1) |
| 16 | "Adding a Shopify brand takes under 10 minutes" | README:130 | as quoted | "is config-driven" | none | UNSUPPORTED | replaced (R1) |
| 17 | Next.js 15 | README:27,147,177 | "Next.js 15" | unchanged | `frontend/package.json:23` @ a53fbfd ("15.5.28") | SUPPORTED | none |
| 18 | RRF k=60 | README:174 | "k=60" | unchanged | `config.yaml:12` @ 51f57f2 | SUPPORTED | none |
| 19 | 6-turn rolling window | README:160 | "6-turn rolling window" | unchanged | `config.yaml:96` `recent_turns: 6` | SUPPORTED | none |
| 20 | all-MiniLM-L6-v2, 384-dim | README:172 | as quoted | unchanged | `config.yaml:8` (384 = that model's published dimension) | SUPPORTED | none |
| 21 **R2** | Diagram LLM | README:158 | "llama-3.1-8b-instant" | "(model set in config.yaml)" | `config.yaml:65-68`: Groq deprecated llama-3.1-8b-instant 2026-08-16; live `/readyz` 2026-12-01: `groq:openai/gpt-oss-20b` | CONTRADICTED | edited (R1), wording per GG decision 8 (R2) |
| 22 **R2** | Tech stack LLM | README:175 | "Groq llama-3.1-8b-instant" | "Groq; model set in config.yaml (currently openai/gpt-oss-20b, as of 2026-12-01), with fallback models" | same | CONTRADICTED | edited, wording per decision 8 |
| 23 **R2** | Streamlit page LLM | spaces/README.md:25 | "Groq (Llama 3.1 8B)" | "Groq (model set in the API's config.yaml, currently openai/gpt-oss-20b, as of 2026-12-01)" | same | CONTRADICTED | edited, wording per decision 8 |
| 24 **R2** | Test count | README:190 | "106 passed, ~50 skipped, 0 errors" | "The full test suite runs in CI on every PR." (no number) | was `reports/soldout_filter_fix_2026-07-12.txt:33` @ db4a6ed (1,325 passed); number removed per GG decision 2 | STALE | number removed |
| 25 **R2** | Eval claim | README:196 | "Eval suite (57 queries)" | "nDCG@5 0.890 (production reranker) vs 0.864 (eval-C variant), diff +0.026, CI [-0.007, +0.076]; 53 queries, 49 with defined nDCG@5; LLM-consensus labels (three model families), not human ground truth; 2026-11-26" | `reports/rerank_gate_2026-11-26/gate_live.md:3-4,9` @ 62d77bb (tracked); judges `scripts/rerank_gate.py:75` (gpt-oss-120b, qwen3.8-27b, claude) | CONTRADICTED | replaced (R1: 32/31 baseline; R2: reranker gate; R3: the "32 queries, 31/32 (April 2026)" reference-harness sentence removed from the README). ordinal alpha 0.866 (nominal 0.700) now cited with definition and link, see Unverified |
| 26 | Initial JS 269.5 KB | README:212 | as quoted | unchanged | `reports/performance-baseline-2026-07-12.md:22` @ b7bb2c2 | SUPPORTED | none (single cold load) |
| 27 | LCP 812 ms | README:213 | as quoted | unchanged | same:11 | SUPPORTED | none (single run) |
| 28 | TBT 2.5 ms | README:214 | as quoted | unchanged | same:12 | SUPPORTED | none (single run) |
| 29 | CLS 0 | README:215 | as quoted | unchanged | same:13 | SUPPORTED | none (single run) |
| 30 | Python 3.11 badge | README:3 | as quoted | unchanged | `pyproject.toml:4`, `Dockerfile:10` | SUPPORTED | none |
| 31 **R2** | License MIT badge/section | README:4,239 | badge links to a missing `LICENSE` | badge and "MIT. See [LICENSE](LICENSE)." resolve to a new standard MIT `LICENSE` (Gaurav Gandhi, 2026) | `LICENSE` @ e7768c0; `spaces/README.md` `license: mit` | UNSUPPORTED | LICENSE added (GG decision 9) |
| 32 **R2** | Cloud Run project | README:6 | "project `iconic-reactor-496423-m4`" | "project `stylemaitri-prod-260813`" | `gcloud run services list` 2026-12-01 (project stylemaitri-prod-260813, service asa-stylist-api, revision 00060-gif 100 %); `DEPLOY.md:1252` (iconic-reactor retired) | CONTRADICTED | fixed (found while verifying the served index; not on GG's list) |
| 33 **R2** | Intent accuracy 93.8% (n=211) | .portfolio/metrics.json:9 | "Intent-parsing accuracy 93.8% (n=211)" | entry removed | was `reports/final_scorecard_2026-07-12.txt:109` @ db4a6ed (rule-based parser, own fixtures; NOT the DistilBERT router) | SUPPORTED (as a parse exact-match only) | removed per GG decision 4. Consumer: gg-portfolio `scripts/refresh-metrics.mjs` logs the missing id as "no longer present ... needs a human look" and keeps the site value, so nothing breaks, but gg-portfolio still shows 93.8% (`content/products.ts`, `content/case-studies/style-maitri.ts`, `content/resume-metrics.json`, `content/metrics.json`, `content/provenance.md`) until edited there |
| 34 **R2** | Catalogue size | .portfolio/metrics.json:17 | "~52K items across 8 stores" | "88,947 searchable items across 38 indexed stores", measured_at 2026-12-05, source `reports/served_index_2026-12-05.md:8` @ b9c3dc9 (log `nonfashion_index_scan`: 89,407 indexed minus 460 excluded by the allowlist) | served index 2026-12-01 (live `/readyz` items_served 89,407) | STALE | updated; moves forward in time so the refresher's regression guard accepts it |
| 35 **R2** | Cold-start wording | frontend/lib/copy.ts:41,52 (now 39-43, 52+) | "This can take about a minute." | "The first request after a long idle period can take up to about a minute." (slowStart.message) | PR #140 cold-start A/B (Dec 2026, comment 7422437756): current ONNX image first request to answer 45.8-51.8 s, n=5 true cold starts (torch image 63.2-84.5 s; earlier Nov 2026 A/B 59-94 s) | UNSUPPORTED | changed (GG-reviewed copy, decision 7); tests and e2e updated. Busy notice "try again in about a minute" (line 52) is a retry hint, not a cold-start claim, left unchanged |
| 36 | Taglines, "No sign-in needed", chips | frontend/lib/copy.ts:10-36 | no numbers | unchanged | code behaviour; copy.ts header forbids counts/claims | SUPPORTED | none |
| 37 | Site/OG description | frontend/app/layout.tsx:25-36, opengraph-image.tsx:13 | qualitative | unchanged | no figures | SUPPORTED | none |
| 38 **R2** | "42% off", "52% off", "Free shipping over ₹999", "loads instantly" | frontend/app/pdp-demo/**:50,71,90,109,318, page.tsx:103 | mock figures with no label | visible note under the price block: "Demo data: prices, discounts and shipping offers are illustrative."; index page "loads instantly" replaced by "Prices and discounts on the demo pages are illustrative demo data." | mock merchant page, publicly reachable (`publicPaths.ts:22`); real cold start 59-94 s contradicts "instantly" | UNSUPPORTED | labelled (GG decision 6); "loads instantly" removed |

## Rows changed by revision 2

4, 5, 6, 7, 8, 9, 10, 11, 12, 21, 22, 23, 24, 25, 31, 32, 33, 34, 35, 38.

## Proposed repo description (NOT applied)

> AI stylist for Indian occasion wear: budget-aware outfits and search across ~89K items from 38 Indian D2C stores

112 characters (limit 140; counted with `len()`). Replaces the earlier draft, which carried nDCG@5 and
"LLM-consensus labels" (architect decision 2026-12-05). Facts and sources:

- "~89K items": 88,947 searchable (89,407 indexed minus 460 excluded), `reports/served_index_2026-12-05.md` @ b9c3dc9
  (log `nonfashion_index_scan`, revision 00095-gap). "38 stores": 38 indexed stores (`reports/served_index_2026-12-01.md:79`;
  per-store eligible counts not measured).
- No eval figure is in the description, so there is nothing to keep in sync with `reports/rerank_gate_2026-11-26/`.
- "AI stylist for Indian occasion wear: budget-aware outfits and search" is a product description, not a measured
  claim: occasion and budget handling are in the code (`src/agents/`, wedding/occasion chips and budget parsing)
  but no metric backs "budget-aware"; the architect/GG approve the wording.
- "budget-aware" (dated 2026-12-17): backed by the 36-cell grid (2 genders x 3 occasions x 6 budgets,
  1000 to 8000 INR), `python scripts/outfit_budget_grid.py --index-dir <local unified index>`, offline, no LLM,
  public view, run at 5b73542 (branch feat/bridal-jewellery, on origin/master 5ed8bfc): **30/36 cells with >=3 cards,
  0/36 over budget**. Same as PR #141 (30/36, 0/36); #135 had 29/36. The 6 short cells are exactly the six
  1000 INR cells (2 cards each). Rule: `evals/outfit/joint_selection_gate_rule.md`.
  Re-run after the pool cache (see `reports/bridal-jewellery/report.md`): still 30/36 cells >=3 cards and 0/36 over budget in a fresh process (and 30/36 at bonus 0, the master-equivalent). The earlier 05af913 run (uncached pool) also gave 30/36; 10 to 11 of 36 cells differ in item ids from bonus 0 (women sangeet and wedding_guest at 1500 to 8000). Joint selection fell back to greedy on its wall budget in 1 to 3 cells per cold-process grid run (first pool queries miss) and 0 warm (0 at bonus 0); uncached it was 4 and 7. This is a statement about composed looks on the local index,
  not about retrieval relevance.

Not applied: GG applies it in GitHub Settings. The topics list is also still to check.

## Items still needing GG (flagged, not changed)

- Apply the proposed repo description above; check the GitHub topics repeat no old figure.
- gg-portfolio still shows "Intent-parsing accuracy 93.8% (n=211)" in `content/products.ts`,
  `content/case-studies/style-maitri.ts`, `content/resume-metrics.json`, `content/metrics.json` and
  `content/provenance.md`; remove or reword there (separate repo, not touched). Its `catalogue-size`
  entry will pick up the new value on the next refresh PR.
- Krippendorff alpha for the reranker labels (0.866 in the brief) could not be verified, see below.
- Served index has no manifest and no build id (legacy flat layout, objects from 2026-08-13); the V3
  pinned-build rollout has not been started. Counts above are derived from the served catalogue, not a
  manifest.
- README demo table lists only 8 brands; the live index serves 38 stores. Berrylush, Global Republic, Libas
  and the rest are not in the table (a sentence now says so).
- `DEPLOY.md:178,242` still name the retired project `iconic-reactor-496423-m4` (outside this audit's
  scope; row 32 fixed the README only).
- Sample IN gender/category columns in BRANDS.md and the "Top categories"/"Gender" columns were not audited.
- Cold-start range cites `STATE.md:279`, an untracked local file; if a tracked artifact is wanted, the A/B
  data needs committing under `reports/`.
- Frontend changes (rows 35, 38) were not run locally (no `node_modules`): CI runs lint, typecheck, vitest.
  Screenshots for /pdp-demo/snitch (before/after) and the slow-start skeleton are for the architect.

## Unverified

- "Krippendorff alpha 0.866, three model families": RESOLVED. Three families is confirmed
  (`reports/rerank_gate_2026-11-26/gate_live.md:9`; `scripts/rerank_gate.py:75`). 0.866 is the ORDINAL-metric
  alpha over the 961 stage-2 retrieval-eval items (graded 0/1/2, three judges), bootstrap CI [0.848, 0.884];
  the NOMINAL alpha on the same data is 0.700 [0.671, 0.729]. Both are reproduced exactly by
  `evals/retrieval/label_agreement.py` and documented in `docs/evals/stage2-labelling.md` (folded in from
  PR #155). The README now cites 0.866 with that definition and the link, and states 0.700 beside it. These
  are agreement among LLM judges, not agreement with human ground truth, and they describe the stage-2
  retrieval labels, not the reranker-gate labels.
