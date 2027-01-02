# First gated catalogue rollout: pre-registered gates

Status: pre-registered 2026-12-19, before any rollout run. The thresholds below are fixed. They are not
tuned after the results are seen. A change to any of them needs a new architect decision recorded here
with its date, made before the run it applies to.

Scope: the first `catalogue-refresh.yml` run on master with `publish=true` that rolls a refreshed
index out to the `asa-stylist-api` Cloud Run service. Later scheduled runs keep the per-run checks in
section 4. They do not repeat the launch gate in section 3.

## 1. Before the rollout: master rehearsal (`publish=false`)

- The run starts from the seeded served index (`seed_from_bucket.py`). It does not start from a
  branch artifact.
- **Reported per store:**
  - base rows;
  - rows dropped as absent from the sitemap;
  - rows carried over, refetched and new.
- **Reconciliation:** the drop is compared with the 16,833 sitemap-absent rows measured on
  2026-12-14. Re-listed items, blocks of large drops and partial sitemaps are explained per store.
- **Proceed only if** the total drop is within +-15% of the expected count, or the difference is fully
  explained per store. The verdict is computed by `scripts/ops/drop_reconcile.py`, in the order given in its
  docstring: INCONCLUSIVE, HOLD, PROCEED, PROCEED (explained), HOLD. Only the two PROCEED verdicts
  (exit 0) allow the rollout.
- **Dead links:** n=40 from carried-over rows, plus n=40 overall.

### Amendment 2026-12-27: sitemap first for stores with no saved crawl position

Architect and GG decision, recorded before any run it applies to. **It changes the fetch procedure only.
The thresholds, the verdict rules and the request limits in this document and in
`incremental-build-rules.md` are unchanged.**

- **Why.** The seeded served index carries no saved crawl positions. Without a position a store starts a
  page crawl, which never reads a sitemap. Only a complete sitemap can drop a row, so nothing could be
  dropped and the verdict would be INCONCLUSIVE whatever the stores answered.
- **What changes.** A store that has rows in the previous state but no saved position reads its sitemap
  first. It then starts the page crawl with what is left of the same per-store request budget.
- **What a sitemap read allows.** A complete sitemap makes the existing drop rule run (every child
  answered 200 and parsed, and at least 80% of the previous row count is listed). An incomplete, missing,
  empty, cut-off or errored sitemap drops no row for being absent, and the refusal is an alert or a
  stopped store in the report. As before, a product the crawl fetches and finds sold out is dropped.
- **What stays the same.**
  - Pages never prove absence. No store, libas included, drops a row because a page pass did not list it.
  - The budgets: 60 requests per store, 40 for the 13 slow stores, 70 for libas, with the same gaps and
    the same stop on HTTP 429. Sitemap requests count against the budget.
  - A store with a saved position behaves exactly as before.
    **Amended 2026-12-27 (GG and architect decision; not part of the master rehearsal):** stores with a
    saved position apply the same sitemap completeness checks. A sitemap that is empty, HTML, cut off or
    has a product child on another host or without https stops the store: rows and position are kept and
    one alert is raised. It no longer falls back to collections in that case.
- **Consequence for the report.** Requests saved by page mode are measured only for stores that already
  have a position. A run in which every store starts without one reports none saved.
- Positions from earlier dry runs are not reused.

## 2. Ranking quality and live behaviour

- **nDCG@5 (consensus labels):** the new index is at least -0.03 against the current served index.
- **Strict-gold P@5:** reported. It is not a pass/fail gate.
- **Live queries:** the 8 live queries run twice against the tagged revision, with 0 errors.
- **Shared Groq key:** evals run only after the UTC day's canary has completed and the prod logs
  show a clean 15-minute window. They use gpt-oss-20b only and stop on any fallback or 429.

## 3. Launch gate: dead links, n=200

- **Sample:** n=200 product links from the rolled-out index, stratified at about 5 per store, at no more
  than 1 request/s per domain. robots.txt is respected, and redirects follow the
  `refresh_feed.redirect_target` rules: same site, https, at most 3 hops. The seed is recorded in the
  report.
- **Outcomes:**
  - **Dead:** HTTP 404 or 410.
  - **Alive:** a final 200, including after an allowed redirect.
  - **Unverifiable:** a refused redirect, a robots.txt disallow, robots.txt unreadable, a network
    error, or skipped after a 429. These links are listed separately with their reason.
- **Standard rate:** dead / (n - unverifiable).
  - **Pass:** the point estimate is < 2% AND the Wilson 95% upper bound is < 5%.
- **Strict rate:** (dead + unverifiable) / n, with its Wilson 95% upper bound. It is always reported
  next to the standard rate. It is not a pass/fail gate.
- **INCONCLUSIVE:** this is the result if unverifiable links are more than 10% of the sample (more than 20 of
  200). The gate is not passed. The sample is drawn again with a new seed and the same strata, and both
  seeds are reported.
- **Per-run smoke check:** the n=40 dead-link sample on every refresh run stays as it is. It is not the
  launch gate.

## 4. Rollout mechanics and rollback

- **Before traffic moves**, `deploy.yml` index mode runs:
  - the tag smoke test, including the `/readyz` build assertions;
  - env parity;
  - the docs routes check.
- **After traffic shifts:** a post-shift check. If it fails, traffic rolls back automatically to the
  previous revision.
- **Rollback** means the previous serving revision. Retention runs only after a successful rollout, and
  never marks a build that any existing revision references (see "Retention protection" below).
- **Retention protection** (architect decision 2026-12-20; not a threshold change). Soft delete on the
  index bucket stays OFF (zero-cost rule). The protection is: (a) never mark a build that any existing
  Cloud Run revision (serving or not, tagged or not, any container) or the service template references,
  nor the 3 newest, re-checked against Cloud Run immediately before each marking; and (b) the 1-day
  `customTime` delay before the bucket lifecycle rule deletes. A failed or empty re-check marks nothing.
- **Marked-build refusal** (verifier MED-2; not a threshold change). Before any Cloud Run change,
  `deploy.yml`'s `index-preflight` job refuses a build that is missing, has no manifest, or carries a
  `customTime` on any object (read-only CI reader; fails closed). If retention ever finds a marked build
  that a revision references, it moves its `customTime` to 2100 and fails the job (alert issue). That
  rescue is best-effort, not a guarantee, for a build marked between the preflight and the new
  revision: retention runs only after a successful publish and rollout. Do not start a manual index
  rollout while a `catalogue-refresh` run is in progress, and after a manual rollout of an old build
  check that its objects carry no `customTime` (DEPLOY.md, operating note b).
- **After a successful first rollout:** the daily schedule is enabled in a separate, reviewed change.

## 5. Corroborated large-drop rule (architect and GG decision; PRE-REGISTERED 2026-12-27)

Recorded before the master rehearsal and before any code for it exists. **It does not apply to that
rehearsal**, which runs under the rules above, unchanged. It applies from the first run after it is
built, tested, verified and merged.

It is general: it names no store except the page-capped exclusion below. It replaces the earlier proposal
to drop rows on a verified-complete page pass alone, which was never built.

**Rule.** When a store's complete sitemap lists fewer than 0.8 x the previous row count, the drops are
allowed only if ALL of these hold:

- (a) **Sitemap complete**, under the completeness checks of the sitemap-first change (PR #188).
- (b) ~~**Page pass agrees.** A verified-complete page pass (it ran to a short or empty final page, with no
  non-200 response) whose product count agrees with the sitemap count within 5%.~~ Removed by section 5.4.
- (c) **The rows are really dead.** In a random sample of 40 would-be-dropped rows, drawn with a fixed
  seed, at least 36 are dead under the dead-link gate's definition (section 3).

**If any condition fails**, all of the store's rows are carried and an alert is raised.

- ~~A store whose page listing is capped (libas, 25,000 items) never qualifies.~~ Replaced by section 5.3:
  such a store uses two complete sitemaps instead of the page pass.
- The extra requests count against the store's existing request budget. No budget is raised.
- ~~Listing at least 0.8 x the previous rows: the existing rule applies as before.~~ Replaced the same day
  by section 5.2: the corroborated rule applies when any of three triggers holds.

**How unstated cases are read until the architect decides otherwise.** Each reading is the one that
drops less:

- "Within 5%" is relative to the sitemap count: `abs(pages - sitemap) * 100 <= sitemap * 5`, counting
  distinct products.
- A sampled link that is alive or unverifiable is not dead, so it counts against the 36.
- ~~Fewer than 40 would-be-dropped rows: no sample of 40 exists, so (c) fails and the rows are carried.~~
  Replaced by section 5.3: all of them are sampled.
- ~~All three conditions are met in one run. A budget that ends before all three are checked is a failed
  condition.~~ Replaced the same day by section 5.1, before any run or code.

**Known consequence, resolved by section 5.1.** Condition (c) needs at least 40 requests, and more when a link
redirects. The 13 slow stores have 40 requests per run in total, so none of them can also read a sitemap
and its pages in the same run: they can never qualify in one run. jadeblue, the only store below the 0.8
floor on the 2026-12-14 numbers (4,626 listed, 8,023 rows), is one of them. A store with 60 requests has at
most 20 left for its sitemap and its pages. Letting the evidence build up over several runs would need its
own dated amendment here, including how old the evidence may be.

### 5.1 Amendment: evidence over several runs (architect decision 2026-12-27; PRE-REGISTERED)

Recorded before the first master rehearsal and before any code for section 5 exists. **No threshold and no
verdict rule changes.** The 0.8 floor, the 5% agreement, the sample of 40 with at least 36 dead, the libas
exclusion, the +-15% reconciliation and the verdict order of `scripts/ops/drop_reconcile.py` stay as they
are. What changes is that the evidence for one store may be collected over several runs, so that a slow store
can qualify and its rows are not kept indefinitely.

- **Evidence state, per store:** the sitemap count, the progress and result of the page pass, and the sample
  with its results. It is saved and restored the same way as the crawl positions, in publish-off runs too.
- **Validity: 7 days.** Older evidence is expired.
- **On the run that drops**, all of these hold:
  - the sitemap read in that run is complete (condition (a));
  - its count agrees within 5% with the stored count of a verified-complete page pass (condition (b));
  - the 40-row sample, drawn with a fixed seed, is finished and at least 36 rows are dead (condition (c)).
- **Until all conditions hold:** all of the store's rows are carried and an alert stays open.
- **Expired or inconsistent evidence** restarts the collection for that store.
- **Budgets:** the per-run request budgets are unchanged and remain hard caps.

**How unstated cases are read until the architect decides otherwise.** Again, each reading is the one that
drops less:

- The 7 days are counted from the oldest piece of evidence used: the first page of the page pass or the first
  sampled link, whichever is older.
- A non-200 response during the page pass voids that pass. It starts again at page 1 in a later run.
- The sample is drawn once per collection, from the rows that are would-be-dropped at that moment. A sampled
  row that the sitemap lists again before the drop counts as not dead.
- A finished sample with fewer than 36 dead is a result, not inconsistent evidence. It stands until it
  expires, so a store cannot be sampled again and again until a sample passes.
- Only rows that were would-be-dropped when the sample was drawn, and still are, may be dropped. Later ones
  are carried, and the next run judges them under the usual rule.
- ~~A store that lists at least 0.8 x its previous rows again leaves this procedure, and its evidence is
  discarded.~~ Replaced by section 5.2: it leaves when none of the three triggers holds.
- A publish run accepts evidence only from runs of this workflow on master.

**The rehearsals.** The first master rehearsal is **data collection**. It runs before the changes that the
rollout will use, so its verdict is reported but never allows the rollout. The verdict run is a second
rehearsal on the final code, under section 1 unchanged. Section 1 requires it to start from the served index,
so evidence from earlier publish-off runs must be restorable on its own, without that run's rows. Without
such evidence a slow store below the floor is untested in the verdict run and counts towards INCONCLUSIVE.

The architect approved these readings as written on 2026-12-27.

### 5.2 Amendment: three triggers (architect decision 2026-12-27; PRE-REGISTERED)

Recorded before the first master rehearsal and before any code for section 5 exists. **This makes the rule
stricter: more stores need corroboration, none needs less. The verdict thresholds are unchanged**, and so are
the three conditions, the evidence rules of section 5.1 and the request budgets.

The corroborated large-drop rule applies to a store when ANY of these holds:

- (a) **Size against the rows held:** listed < 0.8 x rows held.
- (b) **Size against the last count:** listed < 0.8 x the previous listed count, when a previous count is known.
- (c) **Share to be dropped:** drop candidates > 20% of rows held.

When none holds, the existing rule applies as before.

**Why.** Listed / held compares sizes only, so it misses a catalogue that was replaced. On the 2026-12-20
sitemaps, mohanlalsons has a size ratio of 0.69 but 94% of its held rows would drop. theamethyststore passes
the 0.8 floor, yet 32% of its rows would drop, and its sitemap shrank from 17,779 to 12,751 in six days.

**How unstated cases are read until the architect decides otherwise.** Each reading is the one that drops
less:

- "Rows held" are the store's rows at the start of the run. "Listed" is the product count of this run's
  complete sitemap. "Drop candidates" are held rows whose handle that sitemap does not list and whose product
  was not fetched in the run.
- The comparisons are strict: exactly 0.8 x, or exactly 20%, does not trigger.
- After (b) triggers, the previous listed count stays at the value from before the fall. ~~It moves to the new
  count only when the store's drops are allowed under this rule or when no trigger holds.~~ (When it moves:
  section 5.3.) Otherwise the next run would compare the fallen count with itself and drop the rows without
  evidence.
- Only complete sitemaps give a previous listed count.
- A store under the rule leaves it when none of the three triggers holds, and its evidence is discarded.

**Known consequences, measured offline on the 2026-12-20 sitemaps against the 89,407 served rows** (previous
count = 2026-12-14). The second and third are resolved by section 5.3:

- Ten of the 38 stores trigger: mohanlalsons, jadeblue, kalpraag, chappers, libas, theamethyststore,
  mortantra, tjori, vastramay and kisah. They hold 18,299 of the 19,648 drop candidates.
- **libas triggers (c) (35.1%) and can never qualify**, because its page listing is capped. Its 5,164 rows
  would always be carried. On 2026-12-14 the same number of its rows was absent, 30.7% of the 16,833
  baseline. A store whose drop is refused counts as untested, and the limit is 15%, so under the unchanged
  verdict rules a run in which libas triggers is INCONCLUSIVE.
- chappers has 21 drop candidates, fewer than the 40 a sample needs, so it can never qualify either.
- The rule judges one run at a time. A store that loses just under 20% in each of several runs never triggers.

### 5.3 Amendment: page-capped stores, small samples, frozen count (architect decision 2026-12-28; PRE-REGISTERED)

Recorded before the first master rehearsal and before any code for section 5 exists. **The verdict thresholds
are unchanged**: the +-15% reconciliation, the 15% limit on untested rows and the verdict order of
`scripts/ops/drop_reconcile.py` stay as they are. So do the three triggers, the 5% agreement, the 36 of 40,
the 7-day validity and the request budgets. Unlike section 5.2, points 1 and 2 do not make the rule stricter:
they give two kinds of store that could never qualify a way to do so.

1. (Removed by section 5.4.) **Page-capped stores** (libas, and any store whose page listing is capped below its catalogue size). The page
   pass, condition (b), is replaced by **two complete sitemaps**. Both pass the completeness checks of PR #188,
   they are fetched **at least 24 hours apart**, and their product counts agree within 5%. The sample of 40
   with at least 36 dead is still required. The multi-run evidence rules and the 7-day validity of section 5.1
   apply unchanged.
2. **Fewer than 40 drop candidates.** ALL candidates are sampled, and at least 90% must be dead, rounded up. The
   other conditions are unchanged.
3. **Frozen previous count (confirms section 5.2).** After trigger (b) fires, the previous listed count stays
   at its value from before the fall until corroborated drops are executed or the store recovers to at least
   0.8 x that value.

**How unstated cases are read until the architect decides otherwise.** Each reading is the one that drops
less:

- A store is page-capped only when its complete sitemap lists more than 25,000 products, the most that the
  page listing returns. A page pass that stops for any other reason, such as the request budget or a non-200
  response, does not make a store page-capped.
- One of the two sitemaps is the one read in the run that drops. The 24 hours run from the end of the earlier
  read to the start of the later one. "Within 5%" is relative to the later count.
- The earlier sitemap counts as evidence for the 7 days: it may not be older than that when the rows drop.
- A row may be dropped only when it is absent from both sitemaps.
- "Rounded up" is the smallest whole number that is at least 0.9 x the candidates: 19 of 21, and all of them
  when there are fewer than 10. The number of candidates is taken when the sample is drawn.
- A drop in a publish-off run is not an executed drop: it does not move the frozen count of point 3.

### 5.4 Amendment: the sitemap is the source of truth (architect decision 2026-12-28; PRE-REGISTERED)

Recorded **after** the first master rehearsal (run 52312146949, data collection, verdict INCONCLUSIVE) and
based on what it measured, so that run cannot be used to confirm it: it is tested on a fresh verdict run.
Recorded before any code for section 5 exists. **The verdict thresholds are unchanged**: the +-15%
reconciliation, the 15% limit on untested rows and the verdict order of `scripts/ops/drop_reconcile.py`. So
are the three triggers of section 5.2, the 36 of 40, the 90% for small samples and the 7-day validity.

**Why.** Stores' feeds return products that their own sitemap does not list. Of 82 links to unlisted products
checked on 2026-12-28 at six stores, none reached a live product page: 76 answered 404 and 6 redirected to a
collection page. No store's sitemap listed a product that its finished page pass lacked. A page pass is
therefore the weaker source and cannot corroborate the sitemap.

1. **Source of truth.** The complete sitemap, under the completeness checks of PR #188. A served row absent from
   it is a drop candidate. Condition (b) of section 5, "page pass agrees", and the two sitemaps of section 5.3
   point 1 are REMOVED.
2. **Untriggered stores.** Candidates drop on absence from the complete sitemap alone.
3. **Triggered stores** (any of the triggers a, b, c). Candidates drop only after a fixed-seed sample of 40
   candidates has at least 36 dead. With fewer than 40 candidates all are sampled and at least 90% must be dead,
   rounded up. Evidence over several runs, the 7-day validity and the frozen previous count stay as they are.
   libas follows the same rule as every other store.
4. **One definition of dead**, the same function for every sampler and for the gate of section 3 (this replaces
   the definition there):
   - **Dead:** HTTP 404 or 410; or a redirect that, after its same-site hops, ends on a page that is not a
     product page (a collection, the home page, search).
   - **Live:** a final 200 on a product page, redirected or not.
   - **Unverifiable, not dead:** a network error, a 429, and everything else section 3 lists as unverifiable.
5. **Products only the feed shows.** A product is added to the index, or kept in it, only if the complete sitemap
   lists it. When a store's sitemap is unusable in a run, nothing new is added for that store, its existing
   rows are carried and an alert is raised.
6. **One hard cap per store and run.** Every request to a store's hosts counts against it: robots.txt, sitemap,
   feed, single products, every sample and every redirect hop. The caps are the existing budgets. An evidence
   sample that does not fit continues in the next run; for the samples of a single run see decision 1 of
   2026-12-29 below.
7. **Evidence-only runs** (sitemap and samples, no feed crawl) for triggered stores may run up to twice a day, at
   least 8 hours apart, on master only, each within the same cap.

**How unstated cases are read** (approved by the architect on 2026-12-29; the one on unverifiable links was
changed by that decision):

- Point 5 does not go around point 3: at a triggered store, a held row that only the feed shows is a drop
  candidate like any other, and it is carried until the sample passes.
- A held row whose product was fetched in the run under a new handle that the sitemap lists is a renamed
  product: it is updated, not a candidate. This replaces "whose product was not fetched in the run" in
  section 5.2.
- With an unusable sitemap, a held product that the feed shows as sold out is still removed, as today, and
  prices are still updated. Only additions stop. (Exception since 2026-12-30: section 5.6, point 2.)
- A redirect that ends on any same-site page that is not a product page counts as dead, not only the three kinds
  named above. A redirect to another product's page counts as live.
- Links of a triggered store's evidence sample: a link that was never sent (cap reached, or the store had already
  answered 429) stays open and is sent in a later run. A link that was sent and is unverifiable (network error,
  429, timeout) gets ONE retry in a later run within the evidence window. It counts against the 36 only if it
  is still unverifiable after that retry.
- An evidence-only run adds, updates and drops no row. "A day" is a UTC day; the 8 hours run from the end of one
  run to the start of the next.
- Of the approved readings in section 5.3, those about page-capped stores and the two sitemaps no longer
  have anything to apply to. The others stand.

**Decisions of 2026-12-29** (architect), recorded before the verdict run. **The verdict thresholds are unchanged.**

What already had code when these were recorded (this also corrects "before any code for section 5 exists" at the
top of this section):

- On master: rows absent from a complete sitemap drop at stores that list at least 80% of the rows held; a refused
  drop, and an unusable sitemap at a store with no saved crawl position, carry the rows and raise an alert; a
  fixed-seed sample of drop candidates is reported, without the 36 of 40 condition, and leaves a store that
  answered 429 alone; the fetch stops at a 429 on its first read of the store's robots.txt, and at libas, when it
  runs with its raised budget (the default), on any first 429; the collection pass, when it has a sitemap
  listing, adds only products that it lists (part of point 5).
- In open PRs: the completeness checks and alerts for stores with a saved position (#196); the hard cap of point 6
  (#199); the definition of dead of point 4 (#184); the 429 stop for the other two samples (#198, part of
  decision 4).
- Not built: triggers (b) and (c), the frozen previous count, evidence over several runs, the 36 of 40 and 90%
  conditions as a gate, the rest of point 5, evidence-only runs, the sample reserve, decisions 2, 3 and 5, and the
  rest of decision 4 (at most stores the fetch still retries once after a 429, and after a 429 on the second read
  of robots.txt it still asks for the collection list).

1. **Sample requests are reserved.** Before a store's fetch starts, the requests its sample links need (links x
   request cost, redirect hops included) are set aside inside its one hard cap. Links that are still unsent after
   that count as unverifiable.
2. **Wrong removals by the content filters.** The rehearsal removed 24 real products: 18 as religious decor and 6
   held back because title and type seemed to disagree. They are fixed in a separate PR, with all 24 as test cases and
   a before/after comparison over the full rehearsal catalogue. None of the 9 correct religious-decor removals or
   the 220 "not fashion" removals may come back.
3. **Emptied descriptions.** A held product whose store has emptied its description is kept, with the description
   already held, when the complete sitemap lists it and it is in stock. A new product without a description gets a
   text built from its title, product type and tags, and its row is flagged.
4. **Stop after a 429.** After any 429 from a host, no further request goes to that host in the run. That includes a
   429 on a second read of robots.txt.
5. **Sitemap freshness.** A store's sitemap is read at least once per UTC day. A continuing run on the same UTC day
   may reuse the stored listing when that is less than 24 hours old; otherwise it reads the sitemap again before
   anything else (robots.txt apart). Without a complete listing less than 24 hours old nothing is added and
   nothing is dropped; price and sold-out updates of rows already held may continue. The request caps do not
   change.

How decision 1 and the reading on evidence links fit together, until the architect decides otherwise: the samples
of the would-be index and of the carried rows belong to one run, so their unsent links count as unverifiable in
that run. The evidence sample of a triggered store runs over several runs, so its unsent links stay open until the
evidence window ends.

How decision 5 and sections 5.1 and 5.2 fit together, until the architect decides otherwise (the stricter reading): the
run that drops rows of a triggered store reads that store's sitemap itself, as section 5.1 says, and does not reuse
a stored listing. A held product that the feed shows as sold out is removed as an update, not as a drop. In
every other continuing run that reuses a listing, "this run's complete sitemap" in section 5.2 means the reused listing.

### 5.5 Decisions recorded on 2026-12-30 (architect)

Recorded after the first master rehearsal and **before the verdict run**. The code of section 5.4 was being
written when they were recorded and was not on master. **The verdict thresholds are unchanged**, and so are the triggers,
the 36 of 40 and the request caps.

1. **At most a few links per store, and two dead rates.** A run's sample of carried rows takes at most 5 links
   per store, and its sample of the would-be index 1 link per store. A capped sample over-represents small
   stores, so every sample's dead rate is reported two ways: **raw**, and **weighted by each store's share of
   the sampled population**. **A gate that uses a capped sample uses the weighted rate.**
2. **The run that drops reads the sitemap itself.** A run that drops rows of a triggered store reads that
   store's sitemap in the same run. This confirms the stricter reading at the end of section 5.4.
3. **A second evidence run on the same UTC day** may reuse the listing read in the morning, for sampling only.
4. **Products the feed cannot reach** (libas lists more than the 25,000 products its feed returns): they are
   fetched one by one at the lowest priority, after the sitemap, the samples and the feed, inside the hard cap.
   Such a product enters the index only once it has been fetched.
5. **Products without a description** (this refines decision 3 of 2026-12-29): sale and logistics tags are left out
   of the text built from title, product type and tags. A product that has only a title is kept when the fashion
   classifier can assign it a type from the title, and left out when it cannot.
6. **Sitemap freshness** (confirms decision 5 of 2026-12-29): a store's sitemap is read at least once per UTC day,
   before anything else except robots.txt.
7. **One retry for unverifiable links** (confirms the reading in section 5.4): an evidence link that was sent and is
   unverifiable gets one retry in a later run inside the evidence window. It counts against the 36 only if it is
   still unverifiable after that retry.

**How unstated cases are read until the architect decides otherwise:**

- "Sampled population" is the set of rows the sample could have drawn: all rows of the would-be index, or the
  rows carried without a refetch. A store whose sampled links are all unverifiable has no rate; it is left out of
  both rates, and its links are reported.
- The weighted rate is a point estimate. The bound of section 3 (Wilson 95%) is defined for a plain count. Section 3
  samples about 5 links per store, so it is a capped sample too, and how its upper bound is computed from
  weighted links was open when this section was written; section 5.6, point 1 decides it.
- Decision 3 does not go around decision 2: a listing that was reused never drops rows of a triggered store.

### 5.6 Answers recorded on 2026-12-30 (architect and GG)

Recorded **before the verdict rehearsal**, after the autonomous run of 2026-12-29 raised the questions. The two
thresholds of section 3 (2% and 5%) are unchanged; point 1 says how they are computed from weighted links and adds a
minimum effective sample.

1. **The gate with weighted links** (section 3, and any other gate on a capped sample). With `d_i` = 1 for a dead link
   and 0 otherwise, and `w_i` the weight of link i:
   - dead rate `p = sum(w_i * d_i) / sum(w_i)`;
   - effective sample size `n_eff = (sum(w_i))^2 / sum(w_i^2)`;
   - the Wilson 95% upper bound is computed with `p` and `n_eff`.
   - **Pass:** `p` < 2% and the upper bound < 5%.
   - **INCONCLUSIVE, sample again:** `n_eff` < 100, or more than 10% of the links unverifiable.
2. **A sitemap that answers 500 at a store without a finished crawl:** the store is skipped in that run. Its rows are
   carried, an alert is raised, and the next run tries again. No page is read, so its prices and stock are not updated in
   that run. This is an exception to the reading in section 5.4 that prices are still updated with an unusable sitemap.
3. **Evidence that cannot be read never stops a refresh.** The collection starts again for the store concerned, or for
   every store when the whole file is unreadable, and an alert is raised.
4. **Sold-out pages in a sample count as not dead.** Every sample reports them as a count of their own.
5. **A sitemap that outgrows its store's request cap: open.** The proposal, waiting for GG: cap per store = the larger of
   the current cap and (robots.txt + sitemap requests + 30), at most 150 per run, with the same gap between requests. **No
   cap changes until GG says yes.**

**How unstated cases are read until the architect decides otherwise:**

- In point 1 only links with a dead or live answer enter the sums. The weight of a link is its store's share of the
  sampled population divided by the number of such links from that store, so a store whose links are all unverifiable
  is left out, as in section 5.5.
- Point 2 names 500. The fetch stops in the same way on every other server error and on 401 and 403. For those the
  stop is kept as well: a store that refuses a request is not asked for more pages.

### 5.7 Amendment: renames first, and a result for live products (architect decision of 2026-12-31; PRE-REGISTERED for later samples)

The architect's message calls it "amendment 5.5"; that number was taken by the decisions of 2026-12-30.

**When it was written.** After evidence run 1 (52822801510, 2026-12-30) and because of what that run showed, so run 1 cannot
confirm it. Evidence run 2 (52898791312) was started under section 5.4 before this was recorded, and its results had not
been read. No code for this section existed. **It applies only to samples drawn after the commit that adds this section.**

**Unchanged:** the 36 of 40 (90% below 40), the 15% limit on untested rows, the 2% and 5% of the gate, the three
triggers, the request caps and the 7-day validity of a sample.

**Why.** At the three stores whose samples failed, 31 of the 42 live links were products under a new address (kisah 22,
mortantra 9), and 11 were libas pages at the old address whose stock was not recorded. kisah changed 3,091 of its 3,105
addresses in two days. Counting a renamed product as "not dead" says nothing about whether the other rows are gone.

1. **Renames are resolved before the candidates are formed.** Held rows are matched to the store's feed by product id. When
   the feed shows the id under an address that the complete sitemap lists, the row gets that address and is kept. Only a row
   still unresolved after this step can be a drop candidate. (89,406 of the 89,407 held rows carry the store's product id;
   the other one is a fizzygoblet row.)
2. **What a sampled candidate can be:**
   - **REMOVABLE:** 404 or 410; a redirect to a page that is not a product page; a redirect to a product with a different
     id; a live page of the held product that is sold out.
   - **KEEP:** a live page of the held product, in stock.
   - **RENAME found late:** the held product under an address that the sitemap lists. The link is excluded, another
     candidate is drawn in its place, and the row gets its new address.
   - **UNVERIFIABLE:** everything else, with one retry as before.
3. **The store's result:**
   - at least 36 of 40 REMOVABLE (or 90% of all when there are fewer than 40): the candidates drop;
   - at least 36 of 40 KEEP: the candidates are kept, refreshed and marked *verified unlisted* with the date, and are
     verified again every 30 days;
   - anything else is **MIXED**: no action on all of them. The candidates are checked row by row over several runs inside
     the hard cap, each row is dropped or kept on its own result, and the alert stays open until that is done.
4. **"Tested" is counted in rows.** A store with a drop or a keep result counts in full; a mixed store counts for the rows
   already resolved. Untested share = unresolved candidate rows / baseline.
5. **Sold out in the feed.** A candidate that the feed already shows as sold out is handled by the existing sold-out rule
   and is not sampled.
6. **Earlier samples.** Samples that passed under section 5.4 stand. libas, kisah and mortantra get fresh samples under this
   section with a new fixed seed, **20261231**, once the code is on master.

This replaces, for these samples only, "a redirect to another product's page counts as live" (section 5.4) and "sold-out
pages count as not dead" (section 5.6, point 4). For the gate of section 3 and every other sample both stay as they are.

**How unstated cases are read until the architect decides otherwise.** Each reading is the one that drops less:

- **Candidates drop as a block only when the store's feed was read to its end**, or to the 25,000 products it returns at
  most, not more than 7 days before. The sample alone does not protect renamed rows: late renames are left out of it, so it
  could pass while many unsampled candidates are renamed products.
- **When a sample found a rename late, a drop result does not drop the rest as a block.** The other candidates are then
  checked row by row, as in a mixed store.
- The feed requests count against the store's hard cap like every other request. No cap is raised, so a large store
  needs several runs before its candidates are known.
- A feed entry older than 7 days does not resolve a rename.
- A redirect to the held product under an address that the sitemap does NOT list is a live page of the held product: KEEP
  when in stock, REMOVABLE when sold out.
- A page whose product id cannot be read is UNVERIFIABLE when it was reached through a redirect. Without a redirect it
  counts as the held product's page, unless it names another product. A page that does not say its stock is UNVERIFIABLE.
- With fewer than 40 candidates "at least 36 of 40 KEEP" is read as 90% of all, rounded up, like the drop result.
- A sample is MIXED as soon as neither result can be reached any more. Its own answers count as the first resolved rows.
- A keep result, and a KEEP row of a mixed store, holds for 30 days. Such rows are no candidates during that time. A row
  that becomes a candidate later is not covered by an earlier result.
- A row of a mixed store that is still unverifiable after its retry stays, and counts as unresolved.
- A sample drawn under section 5.4 that is still open is finished under section 5.4. When it fails there, the store gets a
  fresh sample under this section.
- A store without a complete sitemap in the run has no known candidates. All its baseline rows count as unresolved, as
  today.
- Candidates that are kept or not yet resolved explain a difference to the baseline in the reconciliation (a bucket of
  its own). The +-15% band and the order of the verdict rules stay as they are.
