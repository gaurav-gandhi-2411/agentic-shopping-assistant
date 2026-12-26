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
