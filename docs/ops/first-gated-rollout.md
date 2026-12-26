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
  - Resolution of an unstated case (orchestrator, Dec 20): any final status that is not 200 and not
    404/410 (403, 401, 5xx, 451, another 4xx, a non-redirect 3xx) is also unverifiable, with the
    reason `other_status:<code>`. A status that could not be interpreted is never scored as a live
    link.
  - Architect decision (Dec 20), registered here before any n=200 gate run: **a product link
    that redirects to a page that is not a product page is dead.** The rule applies only when at
    least one allowed (same-site) redirect was followed and the final response is 200. The final URL
    is a product page when its path, after an optional locale prefix (`/xx` or `/xx-yy`), is
    `/products/<handle>` or `/collections/<collection>/products/<handle>`, with a non-empty handle.
    Any other final path is dead, with the reason `redirect_to_non_product:<kind>`. The kinds are:
    - `homepage`: the path is `/` or only a locale prefix.
    - `collection`: the path starts with `/collections`.
    - `search`: the path starts with `/search`.
    - `other`: any other path.

    A redirect to a different product handle on the same site is alive, because the product is
    still sold under a new handle. A 200 with no redirect is scored as before. The rule is in the
    shared checker, so it also applies to the n=40 per-run smoke check. No threshold changes.
    Implementation detail (not a threshold): path matching ignores the query string, fragment and one trailing slash, decodes percent-escapes once, matches `products`/`collections`/`search` case-insensitively as whole segments, accepts a locale prefix only as the first segment (exactly `xx` or `xx-yy`), and treats an empty segment (`//`) or extra segments after `/products/<handle>` as `other`.
- **Standard rate:** dead / (n - unverifiable).
  - **Pass:** the point estimate is < 2% AND the Wilson 95% upper bound is < 5%.
- **Strict rate:** (dead + unverifiable) / n, with its Wilson 95% upper bound. It is always reported
  next to the standard rate. It is not a pass/fail gate.
- **INCONCLUSIVE:** this is the result if unverifiable links are more than 10% of the sample (more than 20 of
  200). The gate is not passed. The sample is drawn again with a new seed and the same strata, and both
  seeds are reported.
- **Per-run smoke check:** the n=40 dead-link sample on every refresh run stays as it is. It is not the
  launch gate.
- **How it runs:** the `Dead-link launch gate` workflow (`.github/workflows/dead-link-gate.yml`,
  `workflow_dispatch` only, GitHub runner only), which runs
  `python scripts/ops/dead_link_sample.py gate`.
  - **Inputs:** `run_id` (the `Catalogue refresh` run on master that published the rolled-out build;
    its `index-state.npz` is downloaded from that run's artifact, which is kept 14 days), `seed`
    (default 42), `resample_seed` (empty = seed + 1) and `n` (default 200; another value needs
    `allow_non_standard_n` and the result is labelled NON-STANDARD, not the launch gate). The run's
    rollout job must also have concluded success; otherwise the workflow exits 3.
  - **Exit code:** 0 = PASS, 1 = FAIL, 2 = INCONCLUSIVE after the resample. 3 = the gate itself
    errored; it is not a verdict.
  - **Output:** `dead_link_gate.json` and `dead_link_gate.md` (per-store table, dead list,
    unverifiable list with reasons, standard and strict rates, Wilson upper bounds, verdict, both
    seeds), in the step summary and the `dead-link-gate` artifact.
  - **Pacing:** Crawl-delay is applied per domain (a delay above 30 s counts as a robots disallow);
    the 13 slow stores of `delta_fetch.SLOW_STORES` are paced at 3.0 s.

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
- **After a successful first rollout:** the daily schedule is enabled in a separate, reviewed change.
