# DISABLE_API_DOCS: hiding /docs, /redoc and /openapi.json

`DISABLE_API_DOCS` (read in `api/main.py` `create_app`, truthy = `1`/`true`/`yes`, case-insensitive)
creates the FastAPI app with `docs_url`, `redoc_url` and `openapi_url` all `None`, so the three
routes return 404. **App default: unset = OFF = docs stay enabled (behaviour unchanged).** Every
other route, including `/ping`, `/readyz` and the API, is unaffected either way
(`tests/test_disable_api_docs.py`). **Production: the deploy workflow sets it to `true`** (below).

## Acceptance rules for setting it through the deploy config (pre-registered)

Written before the implementation; the tests and mutation checks are judged against these.

1. `deploy.yml` passes `--update-env-vars DISABLE_API_DOCS=true` to `gcloud run deploy`.
2. Parity: the env diff against the serving revision excludes exactly the name `DISABLE_API_DOCS`
   and nothing else. Any other env difference (name, value, secret ref, added or removed) fails.
3. Separately, the new revision must carry `DISABLE_API_DOCS` as a literal value `true`
   (exactly once). Missing, `false`, empty or a secret reference fails with a clear error.
4. On the tag URL, after the smoke test and before any traffic shift: `/openapi.json`, `/docs`,
   `/redoc` must return 404, and `/ping`, `/readyz` must return 200. Any other status, or an
   unreachable URL, fails (fail closed).
5. Rules 2-4 live in stdlib Python scripts under `scripts/ops/` with unit tests on fixture JSON;
   each rule is mutation-checked (remove the allowlist, allow any env, skip the assertion).
6. The app default stays OFF (`api/main.py` unchanged).

## How it works now

- Keep-warm: the Cloud Scheduler job `asa-keepwarm-healthz` already targets `/ping` (repointed
  before this change; `/ping` is dependency-free and not intercepted by Cloud Run's front end,
  unlike `/healthz`), so nothing depends on `/openapi.json` any more.
- Deploy: `.github/workflows/deploy.yml` step "Deploy no-traffic tagged revision" passes
  `--update-env-vars DISABLE_API_DOCS=true`. `--update-env-vars` adds/changes only that variable
  and keeps the rest of the inherited env and secrets.
- Parity: the step "Assert new revision kept prod config" runs
  `scripts/ops/check_parity.py rev-prev.json rev-new.json`. It compares env, limits,
  concurrency, timeout, service account and maxScale with the serving revision. The only tolerated
  difference is the env **name** `DISABLE_API_DOCS` (`FLAG_ENV`, with `INDEX_BUILD_ID` the only two excluded names; a deliberate
  hole: its value is not compared, but is asserted separately). The new revision must carry it as
  literal `true` exactly once. Every other env difference still fails the deploy before any traffic
  shift. Adding a second allowlisted name means editing that constant and its tests.
- Route gate: the step "Assert API docs hidden on tag URL" (after the tag-URL smoke test, before
  the traffic shift) requires 404 on `/openapi.json`, `/docs`, `/redoc` and 200 on `/ping`,
  `/readyz`, using the public tag URL and no secrets.
- `deploy/service.yaml` (emergency `services replace` only) carries the variable too, so a replace
  does not silently turn docs back on.

## Rollback

- Preferred: route traffic back to the previous revision (the deploy summary prints the exact
  `gcloud run services update-traffic ... --to-revisions <prev>=100` command; a post-shift failure
  rolls back automatically). The previous revision does not necessarily carry the variable; the
  parity allowlist makes that difference legal in both directions.
- Or redeploy the previous commit. Note this redeploy also sets the variable (the flag is in the
  workflow), so it does not re-enable docs. To re-enable docs, GG removes the flag from
  `deploy.yml` (and `service.yaml`) in a PR, or removes it on the live service by hand:
  `gcloud run services update asa-stylist-api --account=gaurav.gandhi1129@gmail.com --project=stylemaitri-prod-260813 --region=asia-south1 --remove-env-vars DISABLE_API_DOCS`
  (and the next deploy will set it again unless the flag was removed from the workflow).

UNVERIFIED: none of this was run against the cloud in this change (no cloud writes); the first
real run is the deploy triggered by merging it. The `--update-env-vars` semantics are from gcloud's
documented behaviour.
