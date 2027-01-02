# Incremental index builder: pre-registered decision rules (R3 6d)

Committed BEFORE the code that implements it. A later change to any rule below needs a commit to
this file in the same PR as the code change. Code: `src/refresh/` and `scripts/ops/incremental_build.py`.
Nothing here is wired into prod; the builder only writes a state file and a report.

## 1. Content hash and reuse

- Amended (architect decision, PR #143): the builder produces what prod uses, namely MiniLM
  text vectors and CLIP TEXT vectors of `search_text` (the `scripts/build_clip_index.py` path).
  No image is downloaded or embedded; image embeddings are out of scope (see section 6).
- Item key: Shopify product id (string). Hash = sha256 of the canonical JSON of
  `[title, product_type, body_html, price, available]` (title and product_type stripped; price as
  float): the fields that feed `search_text` (name, type, description) plus availability and price.
  image_url, tags and vendor are NOT hashed. Known consequences, accepted: a tag-only or
  image-URL-only change is not picked up until another hashed field changes (the stored row keeps
  the old image URL and gender label meanwhile); a description edit that does not change the
  cleaned `search_text` re-prepares the row but re-embeds nothing.
- Same id AND same hash -> reuse the stored row and both text vectors. No embedding.
- Same id, different hash -> "changed": re-prepare the row. If the new `search_text` equals the
  stored one, reuse both stored vectors (a price or availability-only edit embeds nothing). If it
  differs, re-embed BOTH MiniLM and CLIP text for that row.
- Id not in the previous state -> "new": prepare, embed MiniLM text and CLIP text.
- Previous id absent from the fetched feed, or present but no longer kept (sold out, unpriced, or
  removed by the build filters) -> "dropped".
- "kept" = survives the build filters (`build_unified_index._clean_brand_catalogue` replay, same
  as `feed_delta_funnel`). Items rejected by those filters are not stored, so they are re-prepared
  (cheap, no embedding) each run and never counted as new.

## 2. Embedding cap (removed)

- Decision: the image cap machinery (`IMAGE_EMBED_CAP_PER_RUN`, `--image-cap`, `image_pending`,
  image download) is REMOVED, not repurposed. Both vectors are local-model text encodes
  (MiniLM, CLIP text), cheap on a CPU runner and uncapped, so there is no budget to ration and
  no deferred state to carry. Simpler: every kept row always has both vectors.
- CLIP text encoding must match `build_clip_index.py` exactly: `CLIPEncoder.encode_texts`
  (`src/retrieval/clip_encoder.py`, truncation at 77 tokens, L2-normalised, float32) on
  `search_text.fillna("")`, in batches of 64. Items are encoded by sorted article id.

## 3. Store status and carry-over

- Only `status == "ok"` stores are rebuilt. Every other status (`rate_limited`, `capped`,
  `challenge`, `empty`, `http_error`, `robots_*`, `opted_out`, ...) carries the previous rows over
  untouched (including vectors) and is reported with its status.
- A store in the previous state but absent from the fetch results is carried over, reason
  `not_attempted`.
- Shrink guard: an `ok` store whose kept row count would fall below `SHRINK_GUARD_RATIO = 0.5` of
  its previous count (previous count >= `SHRINK_GUARD_MIN_PREVIOUS = 20`) is carried over instead,
  reason `shrink_guard`, because a silently partial feed must not delete half a store.
- A store with no previous rows and a non-ok status contributes nothing.

## 4. State file

- One file, `index-state.npz`, for a GitHub Release asset on a pre-release tag `index-state-*`.
  No GCS reads in the builder. Uses `numpy.savez_compressed`, loaded with `allow_pickle=False`.
- Per row: store, article id, content hash, catalogue row JSON, `text_vec` (MiniLM, 384) and
  `clip_vec` (CLIP text, 512). No image vectors.
- Header JSON: `schema_version` (int, currently 2; v1 held image vectors and is refused),
  `built_at`, `dims` (`text`, `clip`), `store_status`, `checksum`.
  Checksum = sha256 over the payload arrays (names, dtypes, shapes, bytes, in sorted-name order).
  The reader refuses an unknown schema version, wrong dims or a checksum mismatch; the builder
  treats an unreadable state as a hard error, never as "empty state".

## 5. Gender correction (build-time hygiene)

Applies to rows that are new or changed in this run (stored rows were corrected when built).

- Name gender: the FIRST word of the product name (letters only, lowercased; `Men's` -> `men`).
  men set: men, mens, man, gents, gent, male, boys, boy. women set: women, womens, woman, ladies,
  lady, female, girls, girl. Boys maps to label `men`, Girls to `women` (label domain is
  men/women/unknown; kids handling stays with `is_kids_item`). First word not in either set -> no
  check.
- Conflict: name gender G in {men, women}, current label L in {men, women}, L != G. A label of
  `unknown`/`mixed`/empty is not a conflict (a separate backfill's job).
- Resolution, in this order, first rule that applies wins:
  1. A `unisex` word in name, product_type or tags -> unchanged (ambiguous).
  2. product_type words: if it names exactly one gender: G -> correct, L -> unchanged; both ->
     unchanged.
  3. tags words, same logic over the union of all tags.
  4. No gender evidence in product_type or tags -> correct to G (the leading word decides).
- Every correction is logged `(article_id, store, name, before, after, reason)`; the report carries
  per-store correction counts and the unchanged-but-conflicting ("ambiguous") count.

### 5a. Leading-word guards (amendment, verifier finding M1)

Pre-registered before the code change. The leading-word fallback (and the correction it drives)
must not fire on names where the first word is not a reliable gender signal.

- The leading token is the first WHITESPACE-delimited word (not a letters-only regex split). After
  removing one trailing possessive (`'s` or a curly `'s`), it must be purely `a-z`. A hyphen or any
  other punctuation inside it ("Man-Made", "Woman-Owned", "Men-in-Black", "Boy-friend") means the
  name evidence is unreliable: label unchanged, outcome ambiguous (reason
  `hyphenated_leading_word`), and counted as `gender_ambiguous_hyphenated` (per store and total)
  only when the first hyphen piece is a gender word naming a gender different from the label (i.e.
  the old rule would have corrected it). Such rows are also included in `gender_ambiguous`.
- Denylist of leading two-word phrases whose first word is a gender word but not a gender signal:
  `man repeller`, `ladies man`, `boy friend`, `man made`, `girl friday`. A match stops the
  fallback (label unchanged, no conflict, reason `denylisted_phrase`). Keep this list short; add an
  entry only with a real product name as evidence.
- Product_type/tags evidence still decides first for names that pass both guards, as in section 5.
- Known residual: a name whose first word is a genuine gender word used non-semantically but not in
  the denylist is still corrected when no product_type/tags evidence exists. The correction log
  (`gender_corrections`) is the audit trail for that.

### 5b. The same rule at index load (HYGIENE_GENDER_FIX)

`HybridRetriever.__init__` applies this exact rule to the served index so an index built before the
rule existed is corrected without a rebuild: `gender_hygiene.resolve_gender_frame(df)` runs
`resolve_gender` once per distinct `(prod_name, gender, product_type_name, tags)` tuple (the
builder calls `resolve_gender` per new/changed row; both are the same function, parity test in
`tests/test_hygiene_retype_gender.py`). Only `CORRECTED` outcomes change the label; ambiguous rows
stay as labelled. The corrected label is what the gender pushdown filter and every result card
carry. `HYGIENE_GENDER_FIX=0` (read per search) restores the stored labels. One log event
`hygiene_gender_scan` at load reports rows changed per store and per direction.

## 6. Future item (nothing built): photo-match eval, image-to-image vs image-to-text

Prod photo match embeds the uploaded photo with CLIP and searches the CLIP TEXT index of
`search_text` (image -> text). Catalogue image embeddings (image -> image) were removed from this
builder; they are a possible later experiment, not a commitment. Proposed eval before any build:
a labelled set of query photos with known-good catalogue items, recall@k and precision@k for
image->text (current) against image->image (catalogue images embedded offline) and a blend, with n
and a noise floor stated, on a held-out query set. Only if image->image wins by a pre-registered
margin would a separate, capped image-embedding stage be reintroduced (with its own rules section).

## 7. Change-driven, resumable fetch (R3 6e, architect decision 2026-12-07)

`fetch_pass.py` re-crawled every feed page of every store per run and hit HTTP 429 at ~100 requests
on the large stores (run 47774869490). `scripts/ops/delta_fetch.py` replaces it for the dry run; logic in
`src/refresh/delta.py`, state meta in `IndexState.store_meta` (state-file header, additive: the schema
version stays 2 and older files read as `{}`).

- Etiquette is unchanged and is NOT relaxed to get data: the identified User-Agent, robots.txt, at
  most 1 request/s per domain (`--min-gap` may only widen it), `Retry-After` honoured once when
  <= 60 s, then the store STOPS for the run (cursor and progress kept, status `partial`). No change
  of network, IP, User-Agent or TLS stack, ever.
- Crawl mode (no completed crawl in the state): `/products.json` pages from the persisted cursor
  `next_page`, within the shared per-store request budget (7d; superseded the earlier 60-page default);
  `crawl: complete` on a short or empty page. An empty first page is `empty`, never a complete crawl.
- Sitemap first (2026-12-27; rows in the previous state, no saved position): one full sitemap read, so
  the drop rule of section 8 can run, then crawl mode with the rest of the same budget. A 429,
  other HTTP error, challenge or network error on the sitemap stops the store. A missing (404), invalid,
  cut-off or empty sitemap is a refused drop (`sitemap_not_complete`, an alert) and the crawl goes ahead.
- Sitemap completeness is one check for every store (2026-12-27), with or without a saved position: a
  sitemap that answers 200 but is cut off, empty or not a sitemap, or that lists a product sitemap on
  another host or without https, proves nothing. A store with a position then stops as
  `sitemap_invalid`: rows and position kept, one alert (`sitemap_not_complete`).
- Delta mode (crawl complete): `sitemap.xml` -> `sitemap_products_*.xml` (same site only, https;
  regex-parsed, DOCTYPE/ENTITY rejected). NEW handles and handles whose sitemap `lastmod` is later than
  the stored sitemap lastmod (7d) are fetched one by one (`/products/<handle>.json`) within the shared
  budget; leftovers stay queued. GONE = known handle absent from the sitemap. An empty sitemap, or one
  that drops more than half of >= 20 known handles, fails closed (status `sitemap_empty` /
  `sitemap_shrink`, store carried over, meta unchanged).
- Builder: a `delta_fetch` store is incremental. Previous rows that were not fetched are RETAINED;
  a partial crawl never proves absence, so `known_ids` (ids in the handle map) never drops a row, even
  after a complete page-mode pass (changed 2026-12-20; the report counts what the old rule would have
  dropped as `known_ids_would_drop`, not applied). The only absence-based drop is a complete sitemap
  (section 8). A fetched item that is sold out or unpriced is dropped as before (it was observed). A
  PARTIAL non-incremental feed is carried whole (`partial_not_incremental`). A whole-feed
  (non-incremental, OK) read has no sitemap either, so base rows absent from it are carried too
  (`feed_absent_would_drop` reports what the old rule would have dropped; the workflow currently
  produces no such feeds). A carried store zeroes its `retained`, `sitemap_dropped` and
  would-drop fields. The shrink guard
  still applies; a carried-over store does not advance its cursor.
- Embedders: `RealEmbedder` calls the production loaders (`dense_search.load_text_encoder`,
  `get_clip_encoder`: ONNX by default), pinned by `tests/test_incremental_embedder_parity.py`
  (cosine >= 0.9999 on 100 fixed texts, and against the stored production vectors).
- ONNX files for `embedder=real`: produced only by `scripts/export_onnx.py` (needs torch), which the
  dry run does not install. The workflow restores them from the Actions cache key
  `onnx-models-<hash of export_onnx.py + requirements-export.txt>`. Nothing saves that key yet.
  Smallest way to seed it: a `workflow_dispatch` export job (pip install CPU torch +
  requirements-export.txt, `python scripts/export_onnx.py --out-dir onnx_models`, then
  `actions/cache/save@v6` with that key and path), run once on the dry-run branch.

### 7b. Progress, page cap and memory (after dry run 47779081212)

- Crawl progress is independent of the build: `delta_fetch` writes `fetch-state.json.gz` (cursors and
  handle maps for every store, untouched stores included) right after the fetch, and the workflow
  uploads `catalogue-refresh-fetch` (fetch.json, fetch-state, raw pages) BEFORE the build. The
  final artifact is uploaded with `if: always()`. `prev_run_id` restores the cursors, the previous
  `index-state.npz` when that build finished, and that run raw pages when it did not (they are built
  now). A store that stops on 429/network with no new progress keeps its cursor and is `partial`.
- Page cap (ASSUMPTION, not verified live): page-based `/products.json` ends near 100 pages x 250
  items. Evidence: libas stopped at page 99 (429) and at page ~101 (non-429 `http_error`) at about
  25,000 items. A non-429, non-challenge error (`http_error` or 404) with >= 24,000 handles known
  switches the store to sitemap-driven fetching (`crawl: sitemap`): the sitemap handles not yet known
  are fetched one by one within the shared request budget (7d), the rest queued in the persisted
  handle map. `known_ids` never drops a row, queued or not (only a
  complete sitemap does); when the queue is empty the crawl becomes `complete`. Same etiquette as everywhere.
- State schema 3: the row JSON is one utf-8 blob plus offsets. The v2 fixed-width unicode column
  cost 4 bytes x the longest row x rows and a full copy for the checksum. v2 files stay readable.
  The builder loads one store raw pages at a time (`FeedStore.loader`).
- Memory (synthetic 109,975 products, 38 stores, embedder=fake, cold start, Windows peak working set
  of the build process): 5,145 MB before, 2,140 MB after; warm start from the 105,740-row state
  2,066 MB. The workflow logs `free -m` and `/usr/bin/time -v` peak RSS around the build.

- Crawl positions also travel with a PUBLISHED build (2026-12-27): `state_to_build_dir.py` writes
  `crawl_state.json.gz` next to the index files and `seed_from_bucket.py` restores it, so a scheduled
  run without `prev_run_id` resumes where the last published run stopped. The object is not in the
  manifest (the API never reads it); it carries its own checksum and the sha256 of the catalogue it
  belongs to. Missing or invalid: a warning, and every store starts with its sitemap; one malformed
  position costs only its own store. A build seeded
  from the legacy layout has none. Known limit: a run continued with `prev_run_id` after a build that
  carried a store over (`shrink_guard`) has the advanced position without that store's rows. Do not
  publish such a run; the scheduled path (seeded from the bucket) does not have this. A `prev_run_id`
  run made before canonical handles (fetch-state version 1) is refused.

### 7c. Page cap confirmed, collections fallback, comparison (after dry runs A 47783323634 and B 47785291618)

- The page cap is CONFIRMED: libas page 101 answered `HTTP 400 {"errors":"Page * Limit exceeds the 25000 limit."}`.
- An empty sitemap now records (fetch.json `sitemap_diag`, one line in the detail): the HTTP status, content type
  and entry counts of `sitemap.xml`; per child sitemap its path, verdict (`ok`, `foreign_host`, `not_https`,
  `not_product`), status and `<url>` / product-url counts; whether robots.txt disallows them. Possible causes
  from the code alone (live site unknown): a child on another host (apex vs www) is skipped by the same-host
  rule; `http://` children are skipped; a child without `product` in its path is skipped; a gzip child is
  decoded as text and matches nothing; namespaced tags (`ns:loc`) or CDATA do not match the regexes; a product
  `<loc>` without `/products/<ascii handle>` is skipped. The diagnostics tell which one it is.
- Collections fallback (sitemap yields nothing): `/collections.json?limit=250&page=N` discovery, then
  `/collections/<handle>/products.json` page by page (each collection is under the cap), `all` and `frontpage`
  skipped by `META_COLLECTIONS`, deduped by handle, a product is emitted when unknown or its `updated_at` is
  newer, shared request budget (7d), cursor `coll` (names, idx, page) persisted, a finished
  pass restarts next run. Nothing is marked gone in collection mode (a product outside every collection must
  not be dropped), so removals need a working sitemap or another source.
  Since 2026-12-27 only a well-formed sitemap that lists no products reaches this fallback. One that is
  empty, HTML, cut off or has a foreign or non-https product child stops the store with an alert, so a
  store whose sitemap stays broken gets no price or stock refresh until someone acts on the alert. A 404
  on `sitemap.xml` is treated the same way. A child that answers 429 or not at all keeps the store
  partial and alerts, and so does a request budget that ends inside the sitemap (rollout doc 5.4, point 5).
- `scripts/ops/compare_served_vs_state.py` compares a state with the served catalogue offline (join key
  `article_id`, cross-check `pdp_handle`, public stores only); output in `reports/6e-dry-run/`.
- Vector comparison for a real-embedder run: for items whose `search_text` is unchanged, cosine between the
  state vectors and the served `dense.faiss` / `clip.faiss` vectors (reconstruct by article_id), threshold
  min >= 0.9999 for MiniLM; CLIP text vectors in the served index come from pre-cleaning `search_text` for
  ~27% of rows (measured 2026-12-07), so compare CLIP only where the served and rebuilt `search_text` are
  identical. A fake-embedder state holds hash vectors: that comparison is meaningless.

### 7d. Hosts, lastmod baseline, one request budget, collection order (after dry run C 47794261985)

- Hosts: a child sitemap is followed when its host is the registered domain or its `www.`/apex alias
  (`libas.in` <-> `www.libas.in`), https only; any other host stays `foreign_host`. The throttle keys
  the alias pair as one domain, so the 1 request/s ceiling holds across both. Evidence: libas
  `sitemap.xml` listed 48 children, all on `www.libas.in`; all were rejected.
- lastmod baseline: each handle entry is `[id, product updated_at, sitemap lastmod]`. The two clocks are
  never compared. `changed` = sitemap lastmod later than the stored SITEMAP lastmod. A known handle with
  no stored lastmod (every handle after a crawl, and every handle in a state written before this
  change) gets the lastmod RECORDED and is not refetched (`baseline` count); only handles new to the
  state are fetched on that first delta run. Evidence: run C compared lastmod with `updated_at` and
  nearly every product looked changed (daivik 2,644 of ~2,645).
- ONE request budget per store per run (`--requests-per-store`, workflow input `requests_per_store`,
  default 60) shared by feed pages, collection pages, sitemap requests and per-product requests;
  retries and redirect hops count, and since 2026-12-28 robots.txt and every dead-link sample of the run
  too (`first-gated-rollout.md` section 5.4). The budget is a hard cap (2026-12-27): a
  retry or hop that would exceed it is not sent, and the store keeps its progress as `partial`. A 429 still stops the store for the run. Evidence: run C
  made ~115-121 requests per store and got HTTP 429 on 19 of 37 delta stores; runs A/B made ~60-61 with
  none. Practical burst tolerance is about 100 requests per domain; do not probe for the limit again. The
  sitemap is diffed only when read completely (<= 1 + 60 requests); with a smaller budget the store
  reports `partial` and nothing changes (no cursor for a half-read sitemap: a partial map would read as
  mass removal).
- `sitemap_product_count` (product `<loc>` entries over all `sitemap_products_*.xml`) is recorded per
  store in fetch.json and the table whenever the sitemap is read.
- Page-capped stores (`crawl: sitemap`), per run, in this order: sitemap read (count, lastmod baseline,
  unknown handles) -> collection pass with the remaining budget -> per-product requests for handles
  still unknown (last resort). Collections are read biggest `products_count` first, zero-count ones are
  skipped, `all`/`frontpage` skipped; with a sitemap only handles it lists are tracked. The pass stops
  (`coll_done`, `coll_stalled`) when each of the last `COLL_STALL_PASSES` (3) collections added fewer
  than `COLL_STALL_MIN_NEW` (5) unknown products; later runs skip the pass and use the sitemap path.

## 8. Rollout base and the large-drop rule (architect decision; PRE-REGISTERED 2026-12-16, before the first gated rollout)

Pre-registered before the first gated rollout, so the thresholds below are not tuned on its outcome.
Any change to them needs a dated amendment here, before the run it would affect.

- **Base.** The rollout's previous state IS the served catalogue: `scripts/ops/seed_state_from_served.py`
  reads `catalogue.parquet` + `dense.faiss` + `clip.faiss` (read-only) into the state schema (existing
  vectors, `pdp_handle` as the handle, `content_hash` = `served-seed`, `state.SEED_CONTENT_HASH`).
  It exits 2 when counts, id order or dims disagree. `seed_from_bucket.py` (which reads the Hugging Face copy, never the bucket: `ci-index-cost.md`) then keeps only the rows
  prod serves (stores in `public_stores()`): the stored index also holds four non-public stores
  (23,018 of 112,425 rows on 2026-12-26) that the API drops at load, leaving the 89,407 served rows.
- **Rule (since 2026-12-30; it replaces the 0.8 floor registered on 2026-12-16).** Registered in
  `docs/ops/first-gated-rollout.md`, sections 5.1 to 5.4; the code is `src/refresh/drop_rule.py` (pure) and
  `incremental.plan_sitemap_drop`. In short:
  - The store's **complete sitemap** is the source of truth. Complete: every product child sitemap answered
    HTTP 200 and parsed (`delta_fetch` records `sitemap_children`: path, verdict, http status, parsed, handle
    count; a child not requested, non-200, unparsed, or no evidence at all is incomplete). It is read before
    anything else, once per run; a listing read earlier on the same UTC day may stand in (`listing_reused`).
  - A base row it does not list is a **drop candidate**, unless its product was fetched in the run under a
    handle that is listed (renamed: updated). A product it does not list is never added.
  - **No trigger:** the candidates drop. **Any trigger** (listed < 0.8 x rows held; listed < 0.8 x the last
    count; candidates > 20% of the rows held): they drop only when a fixed-seed sample of 40 has 36 dead links
    (all of them and 90%, rounded up, when there are fewer than 40), and only in a run that read the sitemap
    itself. Until then every row is carried and an alert is raised.
  - The sample is collected by `scripts/ops/drop_evidence.py` between the fetch and the build, over as many
    runs as its links need, valid for 7 days from its oldest link. A sampled row that is listed again counts as not
    dead for good. The sample travels in the artifact `catalogue-refresh-evidence`, encrypted with a key from HF_TOKEN
    (`scripts/ci/seal.py`); every run continues the newest
    one of a master run (`scripts/ops/evidence_source.py`), nobody chooses it. Evidence that cannot be read never stops
    a run: it starts again for the store, or for every store when the whole file is unreadable, and an issue of its
    own names them, on every master run. One exception: a sealed evidence file that does not open with HF_TOKEN, or an
    artifact holding two, stops the run, because a wrong key must never look like damaged evidence. A last listed count that was only in the lost evidence counts as a trigger
    (`last_count_lost`) as long as the store has drop candidates: they stay until a sample shows that they are dead.
    That can last: with fewer than ten candidates every sampled link has to be dead, so one page that still answers keeps
    all of them until it is gone or listed again.
    Every sample reports the sold-out pages it met as a count of
    their own, from the schema.org `availability` of the page's own product (unknown when it cannot be told
    from related products); they are not dead. The last listed count is saved with the crawl
    positions (`previous_listed`) and moves after a fall only when a published build dropped the rows.
  - The comparisons are integer and strict, so exactly 0.8 x and exactly 20% do not trigger.
- **Handle comparison (2026-12-27).** Both sides are compared as decoded text in Unicode NFC
  (`delta.canonical_handle`): a feed gives `blissterry™-joggers`, a sitemap lists
  `blissterry%E2%84%A2-joggers`. No threshold changes. 8 served rows have such a handle.
- **Otherwise** nothing is dropped for that store: its rows are kept (`known_ids` never drops rows),
  and the report records the refusal. Reasons, in the order checked:
  `no_sitemap`, `sitemap_not_complete`, `sitemap_child_failed`, `sitemap_empty`, `not_corroborated`; for a
  store that stopped before its sitemap could be used, `store_stopped`. Per store the report carries
  `sitemap_note`, `triggers`, `corroboration` (the sample's verdict), `candidates`, `candidates_carried`,
  `feed_only_skipped`, `sitemap_listed`,
  `previous_known`, `previous_known_source`, `sitemap_ratio`, `base_rows`, `base_matched`,
  `base_absent`, `sitemap_dropped`; every refusal is also an entry of `sitemap_alerts` (reason, listed,
  previous known, ratio, triggers, candidates, sample verdict, child statuses). A stopped store is carried
  whole and always raises an alert (an opted-out store does not).
- **Alert.** `src/refresh/sitemap_alert.py` renders the prod-alert issue (stable title, one row per
  store with the numbers above) from `sitemap_alerts`; `python -X utf8 -I -m src.refresh.sitemap_alert
  --report out/report.json --out issue.json` (without `-I`: isolated mode drops the working
  directory, so `-m src....` would not import). In `catalogue-refresh.yml` the build job renders it;
  on `publish=true` runs the alert job opens or updates exactly ONE open issue with that stable title
  through `scripts/ops/refresh_alert.py --issue-json` (the V3c prod-alert lifecycle: create, comment
  while open, close on the first publish run with no refused drop). A `publish=false` run only shows
  the table in the step summary, since a rehearsal is not a production event.
- **Replaces** the earlier 0.6 `large_drop` path (apply a drop above 60% of the base when the sitemap
  was complete). Unchanged fail-closed conditions: no sitemap, empty sitemap, no handle overlap.
- **Offline dry run when this was written (2026-12-16; run F sitemaps, 38 stores, vs the served
  catalogue as the base):** applied for 37 stores (12,550 rows dropped), refused for 1: jadeblue,
  `listed_below_floor`, listed 4,626 vs previous known 8,023 (ratio 0.577); the old rule would have
  dropped 4,283 of its rows. Closest applied stores: tjori 0.848 and kalpraag 0.851. mohanlalsons: listed
  2,257 vs 1,733 (1.302), 1,384 rows dropped. Run F predates the child evidence (`sitemap_children`),
  so (a) was taken from run F's `sitemap_complete: true`, which `load_sitemap` only sets after every
  followed child answered 200 and parsed; the first gated run records the children for real.
- **Amendment 2026-12-27 (pre-registered, not built yet).** A large drop will be allowed only
  when a complete sitemap and a dead-link sample of the rows to drop agree:
  `first-gated-rollout.md` section 5. The evidence may be collected over several runs and is valid for
  7 days (section 5.1). A drop is large when the store lists < 0.8 x the rows held or < 0.8 x its previous
  listed count, or when > 20% of the rows held would drop (section 5.2). A store with fewer than 40
  candidates has all of them sampled (section 5.3). Since 2026-12-28 (section 5.4) the complete sitemap
  is the only source of truth: a product that only the feed shows is not added or kept, and every
  request of a run, robots.txt and samples included, counts against one cap per store. Until
  that is merged, the rule above applies unchanged and only a drop below the 0.8 floor is refused. It does not
  apply to the first master rehearsal.
