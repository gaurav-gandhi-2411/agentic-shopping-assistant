# Deployment Guide — Cloud Run + Vercel

Launch checklist (owner / status / evidence per gate): [`docs/launch-gates.md`](docs/launch-gates.md).

## Architecture

Three Cloud Run services (one per brand: `asa-snitch`, `asa-myntra`, `asa-flipkart`) run in
`asia-south1` from a single Docker image, differentiated by the `BRAND` env var. All services
scale-to-zero (min-instances=0). Retrieval indices are loaded
from a shared GCS bucket at container startup, so index refreshes don't require a Docker rebuild.
The Next.js frontend is deployed to Vercel and talks to each backend service directly.

---

## Prerequisites

- `gcloud` CLI installed and authenticated (`gcloud auth login`)
- Docker installed locally
- Vercel CLI installed (`npm i -g vercel`)
- A GCP project with the following APIs enabled:
  - Cloud Run (`run.googleapis.com`)
  - Artifact Registry (`artifactregistry.googleapis.com`)
  - Cloud Storage (`storage.googleapis.com`)
- An Artifact Registry Docker repository (create once):
  ```bash
  gcloud artifacts repositories create shopping-assistant \
    --repository-format=docker \
    --location=asia-south1 \
    --description="Shopping Assistant API images"
  ```
- A GCS bucket for retrieval indices (create once):
  ```bash
  gcloud storage buckets create gs://$GCS_BUCKET --location=asia-south1
  ```
- A Supabase project with the demo schema migration applied (see "Database migration" below)

---

## Environment variables

### Backend (set on each Cloud Run service)

| Variable | Required | Value / Notes |
|---|---|---|
| `BRAND` | Yes | `snitch`, `myntra`, or `flipkart` — selects brand config at startup |
| `DEMO_MODE` | Yes | `true` — enables demo rate-limiting and session endpoints |
| `GROQ_API_KEY` | Yes | Groq inference API key |
| `DEMO_JWT_SECRET` | Yes | Random 32-byte hex secret for demo session tokens |
| `DATABASE_URL` | Yes | Supabase Postgres connection string (`postgresql://...`) |
| `SUPABASE_URL` | Yes | `https://<ref>.supabase.co` |
| `CORS_ORIGINS` | Yes | Single comma-free allowed origin (the Vercel URL). gcloud `--set-env-vars` treats every comma as a separator — a multi-origin value silently corrupts the env block. Use `https://stylemaitri.vercel.app`. |
| `INDEX_STORE_URI` | Yes | `gs://<bucket>/<brand>/` — GCS path to FAISS index + catalogue parquet |
| `LLM_PROVIDER` | Yes | `groq` |
| `SENTRY_DSN` | No | Sentry project DSN; omit to disable error reporting |

### Vercel (set in Vercel project settings or via `vercel env add`)

| Variable | Value |
|---|---|
| `NEXT_PUBLIC_SNITCH_BACKEND_URL` | Cloud Run URL for `asa-snitch` |
| `NEXT_PUBLIC_MYNTRA_BACKEND_URL` | Cloud Run URL for `asa-myntra` |
| `NEXT_PUBLIC_FLIPKART_BACKEND_URL` | Cloud Run URL for `asa-flipkart` |
| `NEXT_PUBLIC_SUPABASE_URL` | Your Supabase project URL |
| `NEXT_PUBLIC_SUPABASE_ANON_KEY` | Supabase anon/public key |
| `NEXT_PUBLIC_BACKEND_URL` | Same as `NEXT_PUBLIC_SNITCH_BACKEND_URL` (fallback for authenticated path) |
| `NEXT_PUBLIC_GOOGLE_AUTH_ENABLED` | Optional. Set to exactly `true` to show the Google button on `/login`; unset = hidden (the Google provider is not configured yet) |

---

## Database migration

Run once before first deploy (or after any schema change):

```bash
DATABASE_URL=<url> alembic upgrade head
```

This creates the `demo_rate_limits` and `demo_daily_stats` tables required by the demo
rate-limiting middleware.

**Migration CI vs. production drift.** CI (`.github/workflows/migration-integrity.yml`) only
proves the migration chain is sound on an ephemeral Postgres (one head, applies from empty,
downgrade round trips, RLS/revoke sanity). It holds no production credentials and does NOT
detect whether production is behind master. That is what the schema-head gate below is for.

### Schema-head gate (fail-closed; migrations are NOT auto-applied by `deploy.yml`)

Decision: `deploy.yml` does not run migrations. Reasons: (1) the deployer service account has
no access to the DB secret and granting it is a new IAM privilege that needs architect approval;
(2) the first auto-deploy after this gate merges would otherwise fail closed on a missing
privilege and block the E9 fix; (3) production migrations require explicit approval per this
runbook. Instead the image carries its expected schema and refuses to be promoted without it.

How it works: the Dockerfile copies `alembic.ini` and `alembic/` into the image; `/readyz`
(`api/routes/health.py`, check name `schema`) reads the image's head revision(s) from those scripts
and compares them with `SELECT version_num FROM alembic_version` (one read-only SELECT on the
app's pooler-safe engine, no DDL, nothing is migrated). Any difference (DB behind, DB ahead,
empty table, missing table, unreadable, several heads not all applied) returns **503** with
`checks.schema = "error: db at <rev>, image expects <head>"` (revision ids only; no URL, no
driver text). With no `DATABASE_URL` the check reads `not configured` and readiness is unchanged.
`scripts/ops/deploy_smoke.py` requires `/readyz` 200 on the **tag URL before the traffic shift**, so
a deploy whose migrations are not applied fails there and production keeps serving the old revision.
`uptime-alert.yml` (`*/15`, probes `/readyz`) will also name `schema` as the failing check.

Operator flow for a PR that adds a migration (production DB changes need explicit approval):

1. Review the SQL offline, no connection made (needs `DATABASE_URL` set only because `env.py`
   builds a URL; any value works offline):
   `alembic upgrade <current>:head --sql` (or `python scripts/run_migrations.py --dry-run`, which
   prints base to head).
2. After approval, apply with the repo's redacting runner on a **session-mode** connection
   (port 5432; do not use the transaction pooler, port 6543, for DDL). MEASURED 2026-11-13
   against the real Supabase pooler host (Supavisor, user `postgres.<project-ref>`): port 5432
   is SESSION mode (two concurrent idle client connections shared a backend in 0/8 trials; a
   session `SET` persisted) and port 6543 is TRANSACTION mode (shared a backend in 8/8 trials).
   These are measurements, not dashboard quotes (the dashboard strings were not read); confirm
   in the Supabase dashboard under Project Settings -> Database -> Connection pooling. The app
   runtime URL is the 6543 transaction-mode one (`create_db_engine` forces
   `prepare_threshold=None`); only migrations use 5432:
   `DATABASE_URL=<session-url> python scripts/run_migrations.py`. Never paste the URL into logs
   or chat.
3. Verify: `DATABASE_URL=<url> alembic current` must print the same revision(s) as
   `alembic heads` (run from the repo at the SHA being deployed).
4. Then run/re-run the deploy; the tag-URL smoke now passes the `schema` check.

When the gate trips (`/readyz` 503, `schema: error: ...`): do not shift traffic. `db at X, image
expects Y` with X older: the migration was not applied, do steps 1-4. X newer than Y: the DB was
migrated by a newer image than the one answering (e.g. a rollback target); either roll forward
or accept that `/readyz` stays 503 on the old revision (liveness and chat are unaffected, only the
readiness probe and `uptime-alert.yml` go red); migrations must stay backward compatible with the
previous image. `unreadable`/`none`: DB unreachable or never migrated, check the secret and the
database. `cannot read image migration heads`: the image was built without `alembic/`, rebuild.
Before merging the PR that introduces this gate, confirm production reports the current head
(`alembic current` = `alembic heads` = 0008 at the time of writing), otherwise the first deploy
fails closed by design.

---

## Build & push Docker image

```bash
GCP_PROJECT="your-gcp-project-id"
GAR_REGION="asia-south1"
GAR_REPO="shopping-assistant"
IMAGE_NAME="asa-api"
IMAGE_TAG="$(git rev-parse --short HEAD)"
IMAGE="${GAR_REGION}-docker.pkg.dev/${GCP_PROJECT}/${GAR_REPO}/${IMAGE_NAME}:${IMAGE_TAG}"

# Authenticate Docker to Artifact Registry
gcloud auth configure-docker "${GAR_REGION}-docker.pkg.dev" --quiet

# Build
docker build -t "${IMAGE}" .

# Push
docker push "${IMAGE}"
```

### ONNX encoders (no torch in the runtime image)

The text encoder (MiniLM) and the CLIP encoder (text + image towers) run on `onnxruntime` CPU
(`src/retrieval/onnx_encoders.py`). The runtime image has no torch, transformers or
sentence-transformers. The Dockerfile has an `export` stage (the only stage with torch) that runs
`scripts/export_onnx.py` at pinned Hugging Face revisions (recorded in each
`onnx_models/<model>/manifest.json` together with file hashes), self-checks each export against
torch (cosine >= 0.99999, else the build fails) and copies only the `.onnx` + `tokenizer.json`
files into `/app/onnx_models` (`ONNX_MODEL_DIR`). The build needs network access to
huggingface.co and the PyTorch CPU wheel index, as the old model-bake step did.

- Local dev with the exported models: `pip install -r requirements-export.txt` then
  `python scripts/export_onnx.py` (writes `onnx_models/`, git-ignored).
- Local dev with the old torch path: `pip install -r requirements-export.txt` and set
  `ENCODER_BACKEND=torch`.
- Index builds (`scripts/build_*`) use whichever backend is configured (default ONNX).
- Changing an encoder revision or the exporter requires re-running
  `scripts/onnx_equivalence_gate.py` (rule: `evals/onnx_equivalence_rule.md`, report:
  `reports/onnx_equivalence/`). Never quantise: the bar was set for fp32.

---

## Deploy backend (unified service)

`pwsh scripts/deploy_backend.ps1` is THE deploy path for the backend (`asa-stylist-api`,
the current unified single-service deployment). NOTE: superseded by the CI deploy path in the
"CI/CD" section at the end of this file (W8); the text below is the legacy local path.
There was no CI deploy path — the GitHub
Actions workflow that used to cover this (`.github/workflows/deploy-demo.yml`) was removed
2026-07-09 because it never had its required secrets (`WIF_PROVIDER`,
`WIF_SERVICE_ACCOUNT`, `GCP_PROJECT_ID`, `GROQ_API_KEY`, `DEMO_JWT_SECRET`, `DATABASE_URL`,
`SUPABASE_URL`, `GCS_BUCKET`) configured on the repo and never ran successfully. Every real
deploy has always happened locally; the script codifies that path instead of a workflow
that only pretended to cover it.

```powershell
pwsh scripts/deploy_backend.ps1
```

Defaults: project `iconic-reactor-496423-m4`, region `asia-south1`, service
`asa-stylist-api`, Artifact Registry repo `shopping-assistant`, image `asa-api`, tag
`wave-deploy-<git short sha>`. Pass `-SkipBuild -Tag <tag>` to deploy an already-pushed
image without rebuilding.

The script builds, pushes, deploys, and moves traffic in one run, verifying two gotchas
that have previously produced a "deployed but not live" or "config silently reverted"
outcome:

1. **Traffic pinning.** `gcloud run deploy` creates a new revision but does not move
   traffic onto it if traffic is pinned to a named revision (this service's traffic
   history has done that before) — the deploy succeeds while the old revision keeps
   serving 100% of requests, silently. The script always runs
   `gcloud run services update-traffic asa-stylist-api --to-latest` after deploying, then
   verifies `latestReadyRevisionName` equals the revision holding 100% traffic before
   declaring success. `--to-latest` reassigns only the untagged 100%-traffic slot; it does
   not remove or reassign existing revision tags (this service intentionally keeps a
   0%-traffic tagged revision, tag `w1test` on `asa-stylist-api-00056-fum`, as a rollback
   reference).
2. **Env-block replacement.** `gcloud run deploy --set-env-vars=...` REPLACES the entire
   env block rather than merging into it — it has previously wiped manually-raised vars
   (`DEMO_PER_IP_HOUR_LIMIT`, `DEMO_DAILY_REQUEST_CAP`) that existed only on the running
   revision. The script deploys with `--image` only, which inherits the previous
   revision's env block untouched. **Never redeploy with `--set-env-vars`.** To change env
   vars, run this as its own separate step:
   ```bash
   gcloud run services update asa-stylist-api --region=asia-south1 \
     --update-env-vars="SOME_VAR=value"
   ```

### Production canary secret (`GET /canary`)

`GET /canary` (api/routes/canary.py) is guarded by env `CANARY_TOKEN`. While it is unset the
endpoint returns 404 by design, so merging the code changes nothing live. To enable it, once
the Secret Manager secret `CANARY_TOKEN` exists (it is created by hand, never by code), run
as its own step (`--update-secrets` merges; never use `--set-secrets` on a live service, see the
gotcha under "LLM provider secrets"):

```bash
gcloud run services update asa-stylist-api --region=asia-south1 \
  --update-secrets="CANARY_TOKEN=CANARY_TOKEN:latest"
```

`scripts/deploy_backend.ps1` and the `chore/w8-deploy-pipeline` deploy.yml (#79) both deploy
with `--image` only, so they inherit this secret from the running revision and need no change.
`scripts/deploy_unified.sh` (legacy, full replace via `--set-secrets="${SECRETS}"`, line 79) would
DROP it: if that script is ever used again, append
`,CANARY_TOKEN=CANARY_TOKEN:latest` to its `SECRETS` string first. `deploy/service.yaml`
is deliberately not edited: a secretKeyRef to a not-yet-created secret would break an
emergency `services replace`.

The `commit` field in the canary response reads env `COMMIT_SHA`, falling back to Cloud Run's
`K_REVISION`. No deploy path sets `COMMIT_SHA` today (images are tagged with the SHA but it is not
passed as an env var), so the field shows the revision name until a deploy step adds
`--update-env-vars=COMMIT_SHA=<sha>`.

The monitor's `?token=` value is recorded in Cloud Run's own request log (the full URL is
logged by the platform and cannot be masked by the app); the `X-Canary-Token` header avoids that.

If a deploy needs to be reverted, the script prints the exact rollback command at the end
of every run:

```bash
gcloud run services update-traffic asa-stylist-api --to-revisions <anchor-revision>=100 \
  --region=asia-south1 --project=iconic-reactor-496423-m4
```

A future CI path (if one is built) should authenticate via Workload Identity Federation
(as the removed workflow attempted) and pass secrets to Cloud Run via `--set-secrets`
against Secret Manager references (see `scripts/deploy_unified.sh`'s `SECRETS` variable
for the reference names already in use), not via plain env-var GitHub secrets — this
avoids both the CI-secrets bootstrap problem that stalled the old workflow and the
env-block-replacement gotcha above.

### LLM provider secrets and switching providers

The only LLM provider key wired into the deployed `asa-stylist-api` is `GROQ_API_KEY` →
`asa-groq-api-key` (a Secret Manager reference, never a plain env var). `OPENROUTER_API_KEY`
(`asa-openrouter-api-key`, added 2026-07-10 after Groq's free-tier daily token quota was
exhausted by heavy testing) and `GEMINI_API_KEY` are no longer referenced by deploy code; the
live service still mounts them until the post-merge ops step below removes them.

**Current chain (authoritative):** Groq models in order (`llm.groq_model`, then
`llm.groq_fallback_models`), each attempt followed by at most one jittered backoff retry on
429/5xx/timeout, then `LLM_BUSY_MESSAGE`. There is no OpenRouter or Gemini tier. The whole chain
has a hard budget of `llm.groq_chain_budget_seconds` (20 s). `reasoning_effort: low` is sent only
to `openai/gpt-oss*` models. The sections below are kept as history where labelled.

**[Superseded - historical; the OpenRouter and Gemini tiers no longer exist, see "OpenRouter removed" below.] As of 2026-07-31, `GroqClient` fell over to a 3-tier chain automatically** on a TPD
(tokens-per-day) 429: Groq → OpenRouter → Gemini — see the former `GroqClient._iter_fallback_tiers()`
in `src/llm/client.py`. No manual `LLM_PROVIDER` env-var swap was needed for a quota outage;
`LLM_PROVIDER=groq` in production then carried an implicit fallback chain for both `chat()`
and `chat_stream()`. Each tier was tried in order; a tier that raised OR returned falsy/empty
content (OpenRouter's free model is a reasoning model that can burn its whole token budget
on hidden reasoning and return `None`; Gemini can return empty output on safety-filtered
responses) was treated as failed and the chain advanced to the next tier — a wired-but-silent
empty response was not treated as success. The chain ended in a user-facing "busy, try again
in a minute" message if literally no tier answered.

**W4 (2026-11): the chain now starts with Groq models from `config.yaml`** (`llm.groq_model`,
then `llm.groq_fallback_models`), each with one jittered retry on 429/5xx/timeout (at W4 these
ran before an OpenRouter tier and, until W7, a Gemini tier; both are gone, see below). Startup calls Groq `GET /models` (5 s): a primary model that is not
listed aborts startup (the Cloud Run TCP startup probe then fails the revision); unlisted
fallbacks are dropped with a warning; if `/models` itself is unreachable the check is skipped
with an ERROR log (deploys must not depend on Groq being up), except a 401/403 which aborts.
`/readyz` makes a real `max_tokens=1` call through the chain (cached 60 s, env
`READYZ_LLM_CACHE_SECONDS`) and also checks the database (error text redacted); it returns 503
if no Groq model answers; the `llm` check string names the model that answered and marks
`FALLBACK` when it was not the primary.

**W7 (2026-11): the Gemini tier and `google-genai` were removed.** The chain is now Groq
models (`llm.groq_model`, then `llm.groq_fallback_models`) -> busy message (the OpenRouter tier was removed afterwards; see "OpenRouter removed" below).
Reason: Gemini was only ever the third-tier fallback (the claims that Cloud Run logs show 0
Gemini lines in 30 days and that the Generative Language API is not enabled in
`stylemaitri-prod-260813` come from the architect review and were NOT re-verified here), and
its job (extra free capacity once Groq runs out) is covered by the Groq model chain, each
model with its own free quota. `LLM_PROVIDER=gemini` is now an error. Past Gemini
measurements in this file are kept as history.

**W7 post-merge ops order (the live service still references `asa-gemini-api-key:latest`;
removing the env from `deploy/service.yaml` does NOT remove it from a running Cloud Run
revision, and the `.github` deploy pipeline deliberately inherits env/secrets from the serving
revision, so it will not remove it either).** In this order, nothing skipped:

1. Deploy a new revision with the secret ref dropped, e.g.
   `gcloud run services update asa-stylist-api --region=<region> --project=<project> --remove-secrets=GEMINI_API_KEY`
   (or a `scripts/deploy_unified.sh` run, whose `--set-secrets` list no longer carries it).
2. Confirm the SERVING revision (`status.traffic`, not `latestReadyRevisionName`) has no
   `GEMINI_API_KEY` env / `asa-gemini-api-key` secretKeyRef:
   `gcloud run revisions describe <serving-revision> --format=json | grep -i gemini` must be empty.
3. Only then disable, and later destroy, the secret version(s) of `asa-gemini-api-key`.
   Disabling or destroying earlier would break any revision that still mounts it.

**OpenRouter removed (post-W7).** The chain is now Groq models (`llm.groq_model`, then
`llm.groq_fallback_models`) -> busy message; `GroqClient._iter_fallback_tiers()` and its
bounded-thread machinery are gone. Why (all three had to hold to keep it in prod, and (c)
is unknown): (a) config names `openai/gpt-oss-20b:free` but nothing enforces the `:free`
suffix; (b) the validity of secret `asa-openrouter-api-key` is unproven (a 2026-07-30 note
found it dead, 401; the 2026-07-31 rotation below was not re-verified); (c) whether the
OpenRouter account can incur charges is UNKNOWN. `OpenRouterClient` and
`LLM_PROVIDER=openrouter` stay as a local-dev PRIMARY provider only. Re-enabling it as a
fallback later requires proving, first: `:free`-only enforcement, key validity, and a
no-charge account.

**OpenRouter post-merge ops order (NOT yet run; one approved step).** The live service still
references both secrets; removing them from `deploy/service.yaml` does not change a running
revision. In this order, nothing skipped:

1. `gcloud run services update asa-stylist-api --region=<region> --project=<project> --remove-secrets=GEMINI_API_KEY,OPENROUTER_API_KEY`
2. Confirm the SERVING revision (`status.traffic`, not `latestReadyRevisionName`) has neither:
   `gcloud run revisions describe <serving-revision> --format=json | grep -i -e gemini -e openrouter`
   must be empty.
3. Only then disable BOTH secret versions (`asa-gemini-api-key`, `asa-openrouter-api-key`).

Worst-case per-call latency is the 20 s Groq chain budget (`groq_chain_budget_seconds`),
a hard cap: each attempt's timeout and each backoff sleep is clamped to what is left, so
wall time is budget + small overhead, then `LLM_BUSY_MESSAGE` and an
`llm_chain_budget_exceeded` log event (fake-clock tested, not measured live); there is no
8 s OpenRouter tier. Streaming: the cap covers time-to-first-chunk only.

Degraded-mode traffic is visible in Cloud Logging via the `llm_fallback_served` event
(`jsonPayload.msg:"llm_fallback_served"`, now emitted when a later Groq model in the chain
serves the request; `from_provider` and `to_provider` are both `groq`, with `from_model` and
`to_model`). Historically it was emitted with `"to_provider": "openrouter"` or Gemini. A turn
that exhausts the chain budget logs `llm_chain_budget_exceeded`. Every `llm_call` log line
carries an explicit `"provider"` field.

**Resolved 2026-07-31 (was "Known gap 2026-07-30"):** `asa-openrouter-api-key` was rotated
to a new version (v2) with a valid key, live-verified against `openrouter.ai/api/v1/auth/key`
and a real `chat/completions` call. The *model* it was pointed at also needed fixing
separately — `google/gemma-3-27b-it:free` was deprecated by OpenRouter entirely (`404`, not
a key problem) — swapped to `openai/gpt-oss-20b:free`. `GEMINI_API_KEY` (secret
`asa-gemini-api-key`) was added as the third tier the same day, after finding the
previously-configured `gemini-2.0-flash-lite` also had zero free-tier quota (`limit: 0`,
confirmed via the API's own error) — swapped to `gemini-2.5-flash`, live-verified working.

**Switching providers is no longer a runtime option in production.** Do not set
`LLM_PROVIDER=openrouter` on the deployed service: its key is not wired, so the container would
fail to construct its LLM client at startup (`OPENROUTER_API_KEY environment variable is not
set`), and a Groq quota outage is handled by the Groq model chain and the busy message, not by a
provider swap. To change which Groq models serve traffic, edit `llm.groq_model` /
`llm.groq_fallback_models` in `config.yaml` and deploy a new revision. `LLM_PROVIDER=openrouter`
remains valid for local development only (needs a local `OPENROUTER_API_KEY`).

**Critical gotcha, learned the hard way (2026-07-10): `--set-secrets` REPLACES the entire
secrets block, exactly like `--set-env-vars` replaces the entire env block** — running it
with only one secret named wiped `GROQ_API_KEY`/`DEMO_JWT_SECRET`/`DATABASE_URL`/
`SUPABASE_URL` from the revision, which then crashed on startup (`ValueError: GROQ_API_KEY
environment variable is not set`) because the container couldn't construct its LLM client.
Worse: `gcloud run services update`'s next incremental call bases its diff on the **last
requested revision template, not the last successfully serving one** — so a second
`--update-secrets` call issued on top of the broken state still didn't recover the missing
secrets, because it was merging into an already-incomplete base. Recovery required reading
every secret's exact `name:key` pair off the **actually-serving** revision (`gcloud run
revisions describe <serving-revision> --format=json | grep -A2 secretKeyRef`, not the
latest/failed one) and re-specifying the full set explicitly in one `--update-secrets` call.
**Always use `--update-secrets`, never `--set-secrets`, for anything short of an intentional
full reset** — and if a revision ever fails to start, immediately confirm which revision is
actually serving traffic (`status.traffic`, not `status.latestReadyRevisionName`) before
touching anything further; Cloud Run does not cut traffic to a revision that fails its
startup health check, so the live service stays safe, but the *next* incremental update's
base can still be silently wrong.

### Free-tier quota ceiling — historical 3-tier chain (measured, 2026-07-30/31, Gemini 2026-08-06)

> **Historical:** the OpenRouter tier (Tier 2) and Gemini tier (Tier 3) below were removed;
> this section is a record of past measurements, not of the current chain. Current chain:
> Groq models -> busy message (no OpenRouter or Gemini tier; see "OpenRouter removed").

Real production traffic on `asa-stylist-api` averages **~2,922 tokens/conversation** and
**~2.07 LLM calls/conversation** (source: 31 real `llm_call` log events across 15 real
conversations pulled from Cloud Run logs, 2026-07-30/31 — this is Groq-tier traffic; the
fallback tiers weren't live yet when this sample was taken).

**Tier 1 — Groq** (`llama-3.1-8b-instant`, source: console.groq.com/docs/rate-limits):
RPM 30, RPD 14,400, TPM 6,000, TPD 500,000. Dividing the daily token budget by the measured
per-conversation cost: **500,000 TPD / ~2,922 tokens ≈ ~170 real user conversations/day**
before this tier exhausts. TPM=6,000/min is a tighter bottleneck than it looks — roughly
**2 conversations/minute** of burst capacity before requests start hitting TPM 429s (short
1s/3s backoff, not a hard failure, but adds latency under bursty concurrent traffic).

**Tier 2 — OpenRouter** (`openai/gpt-oss-20b:free`, source:
openrouter.ai/docs/api-reference/limits): a hard **50 requests/day** cap (not token-based),
or **1,000/day** if the account has ever purchased ≥$10 in credits (this account hasn't, per
`is_free_tier: true` confirmed live 2026-07-31) — adds a flat **+50 conversations/day** once
Groq's tier exhausts, regardless of how token-heavy each conversation is.

**Tier 3 — Gemini** (`gemini-2.5-flash`): Google no longer publishes a static RPD/TPM table
(`ai.google.dev/gemini-api/docs/rate-limits` redirects to the account's own dashboard at
`aistudio.google.com/rate-limit`, which requires login no session here has). **2026-08-06:
measured by controlled empirical probing instead of reading the dashboard** — real,
non-mocked `google-genai` calls against the live API, request shape matched to this app's
own measured production average (system+user prompt sized to land the model's reported
`prompt_token_count` near the ~925-1,739 token range, `max_output_tokens=400` matching
`config.yaml`), sent rapid-fire with no artificial delay until the API's own 429 fired, one
phase at a time, stopping immediately on first failure rather than exhausting the account
(9 total calls: 8 succeeded, 1 hit the limit; ~9,150 tokens spent probing).

- **RPM = 5, authoritative** — read directly off the 429's own structured error body, not
  inferred: `quotaId: 'GenerateRequestsPerMinutePerProjectPerModel-FreeTier', quotaValue: '5'`.
  6 requests landed before the 7th tripped it (window-boundary effect); the quota system's own
  reported value (5) is the number to plan against. In conversations/minute terms (÷ the
  measured ~2.07 calls/conversation): **~2.4 conversations/minute of burst capacity**, the
  same shape as Groq's own TPM-derived "~2 conversations/minute" figure above.
- **TPM: no separate binding ceiling found at realistic sizes** — a second phase sent 2
  requests at ~1,739 input tokens each (1.9x the phase-1 size, still comfortably above this
  app's real per-call average) inside one RPM window; both succeeded with no token-based
  violation. The quotaId itself confirms this is a request-COUNT quota ("...Requests",
  "...PerMinute"), not token-gated, so TPM (if any exists) sits above what this app's real
  conversations would ever approach.
- **RPD / TPD: not measured, deliberately** — discovering these would mean sustaining calls
  past RPM=5 for a full day, i.e. actually exhausting the tier's real daily quota to find its
  edge. That's the opposite of "probe enough to bound the number, not exhaust it," and would
  burn the same quota real fallback traffic might need that day. Do not treat the absence of a
  measured RPD as "unlimited" — it is genuinely unknown, not zero-risk.

**Combined measured floor: ~170 (Groq) + 50 (OpenRouter) = ~220 conversations/day, PLUS
Gemini's own measured ~2.4 conversations/minute of burst capacity once tiers 1+2 exhaust, for
as long as Gemini's (unmeasured) daily quota lasts.** Do not collapse this into a single
combined "conversations/day" number — Groq/OpenRouter's 220 is a real full-day figure, while
Gemini's contribution is a *rate* (minute-level), not yet a *volume* (day-level); multiplying
5 RPM × 1,440 minutes to get a theoretical 7,200/day would be exactly the kind of unverified
extrapolation this section exists to avoid (free-tier RPD caps are routinely far tighter than
RPM×1440 would suggest). All three tiers verified live end-to-end 2026-07-31 (real, non-mocked
calls forcing Groq+OpenRouter failures and confirming Gemini serves a real response, for both
`chat()` and `chat_stream()`); Gemini's RPM specifically re-verified live 2026-08-06.

`DEMO_DAILY_REQUEST_CAP` was lowered from 700 to 150 on 2026-07-31, before the OpenRouter/
Gemini tiers were fixed — it sits below the Groq-only ~170 ceiling so real users hit the
app's own honest "Demo limit reached for today — try again tomorrow" message (see
`api/routes/chat.py` / `api/routes/demo.py`) instead of a raw provider 429 or a multi-minute
hang. (While tiers 2+3 existed they added headroom above 170 and the cap was conservative;
both tiers are gone, so re-derive any cap from the Groq model chain's own quotas, not from
this historical table.)

What it would take to raise the ceiling further, each option labeled with what's actually
verified vs. not:

1. **(Obsolete: the Gemini tier was removed.)** Formerly: check Gemini's real RPD in the
   account's AI Studio dashboard (login-walled); empirical probing deliberately declined to
   chase it since finding it would mean exhausting it.
2. **Groq's paid "Developer" tier** raises limits above the free tier, but the exact TPD/TPM
   numbers and pricing are NOT published on console.groq.com/docs/rate-limits without logging
   into the account's own billing page (console.groq.com/settings/billing/plans) — do not
   assume a number here; this is a paid-tier decision and needs explicit sign-off before
   adoption (project's $0-cost-by-default policy, see CLAUDE.md).
3. **Reduce tokens/conversation** — already relatively lean at ~2.07 LLM calls/turn (the
   router already fast-paths and skips an LLM call for simple product searches, e.g.
   `[router] fast-path: search (items=4) -> respond (LLM skipped)` in the logs); further
   reduction would need prompt-level auditing, not assumed here.

---

## Deploy Cloud Run services (legacy — per-brand)

All three services use the same image and scale to zero (min-instances=0). Cold starts show
the "warming up…" spinner in the frontend.

```bash
# CORS_ORIGINS must be a single comma-free origin. gcloud --set-env-vars treats every comma
# as an env-var separator; adding ",http://localhost:3000" silently corrupts the env block.
CORS_ORIGINS="https://stylemaitri.vercel.app"
GCS_BUCKET="your-gcs-bucket-name"

# Shared flags
COMMON="--image=${IMAGE} --region=${GAR_REGION} --platform=managed --allow-unauthenticated \
  --memory=2Gi --cpu=1 --concurrency=4 --timeout=300"

# snitch
gcloud run deploy asa-snitch \
  ${COMMON} \
  --min-instances=0 \
  --set-env-vars="BRAND=snitch,DEMO_MODE=true,LLM_PROVIDER=groq,\
GROQ_API_KEY=${GROQ_API_KEY},DEMO_JWT_SECRET=${DEMO_JWT_SECRET},\
DATABASE_URL=${DATABASE_URL},SUPABASE_URL=${SUPABASE_URL},\
CORS_ORIGINS=${CORS_ORIGINS},INDEX_STORE_URI=gs://${GCS_BUCKET}/snitch/"

# myntra — scale-to-zero
gcloud run deploy asa-myntra \
  ${COMMON} \
  --min-instances=0 \
  --set-env-vars="BRAND=myntra,DEMO_MODE=true,LLM_PROVIDER=groq,\
GROQ_API_KEY=${GROQ_API_KEY},DEMO_JWT_SECRET=${DEMO_JWT_SECRET},\
DATABASE_URL=${DATABASE_URL},SUPABASE_URL=${SUPABASE_URL},\
CORS_ORIGINS=${CORS_ORIGINS},INDEX_STORE_URI=gs://${GCS_BUCKET}/myntra/"

# flipkart — scale-to-zero
gcloud run deploy asa-flipkart \
  ${COMMON} \
  --min-instances=0 \
  --set-env-vars="BRAND=flipkart,DEMO_MODE=true,LLM_PROVIDER=groq,\
GROQ_API_KEY=${GROQ_API_KEY},DEMO_JWT_SECRET=${DEMO_JWT_SECRET},\
DATABASE_URL=${DATABASE_URL},SUPABASE_URL=${SUPABASE_URL},\
CORS_ORIGINS=${CORS_ORIGINS},INDEX_STORE_URI=gs://${GCS_BUCKET}/flipkart/"
```

---

## Upload indices to GCS

**CRITICAL: always upload after rebuilding the index.** The Docker image does NOT bundle index
files — Cloud Run downloads them from GCS at container startup. If you test locally with a
rebuilt index and skip the GCS upload, production continues to serve the old (stale) index
and local results prove nothing about what the live service returns.

**Never use `--no-clobber`** on an index upload. Stale files already exist in GCS; `--no-clobber`
silently skips them and leaves the old index live.

### Unified index (current deployment — `asa-stylist-api`)

Run after every `scripts/build_unified_index.py` run, or use `scripts/deploy_unified.sh`
which includes this step automatically:

```bash
# Main index files
gcloud storage cp \
  data/processed/unified/catalogue.parquet \
  data/processed/unified/dense.faiss \
  data/processed/unified/dense_article_ids.npy \
  data/processed/unified/bm25.pkl \
  data/processed/unified/bm25_article_ids.npy \
  gs://asa-demo-indices/unified/unified/

# CLIP vectors (image search)
gcloud storage cp \
  data/processed/clip/unified/clip.faiss \
  data/processed/clip/unified/clip_article_ids.npy \
  gs://asa-demo-indices/unified/clip/unified/

# Verify timestamps show today
gcloud storage ls --long gs://asa-demo-indices/unified/unified/
```

Then force a new Cloud Run revision so it cold-starts and re-downloads the fresh index. Use
`scripts/deploy_backend.ps1 -SkipBuild` for this rather than a bare `gcloud run deploy` —
the same image is redeployed unchanged, but the script still runs the
`update-traffic --to-latest` + verify steps, so this cold-restart-only redeploy can't
silently leave traffic pinned to the old revision (see "Deploy backend (unified service)"
above):

```powershell
$currentTag = (gcloud run services describe asa-stylist-api --region=asia-south1 `
  --format="value(spec.template.spec.containers[0].image)") -replace '^.*:', ''
pwsh scripts/deploy_backend.ps1 -SkipBuild -Tag $currentTag
```

### Per-brand indices (legacy — `asa-snitch`, `asa-myntra`, `asa-flipkart`)

```bash
GCS_BUCKET="your-gcs-bucket-name"

gcloud storage cp -r data/processed/snitch    gs://${GCS_BUCKET}/snitch/
gcloud storage cp -r data/processed/myntra    gs://${GCS_BUCKET}/myntra/
gcloud storage cp -r data/processed/flipkart  gs://${GCS_BUCKET}/flipkart/
```

### Relevance regression gate — mandatory before any backend deploy

Run the deterministic eval gate (zero LLM calls, ~2-4 min) and deploy only on `ALL PASS`:

```bash
python scripts/eval_gate.py
```

Thresholds (baseline 2026-07-10: P@5 0.889, NDCG@10 0.914, intent 92.4%, gates 100%):
precision@5 >= 0.80, NDCG@10 >= 0.85, intent all-exact >= 88%, correctness gates at 100%.
A `REGRESSION - do not deploy` line means ranking/parser/composer quality silently dropped —
fix before shipping. Not in ci.yml: `data/processed/unified` is gitignored and CI has no GCS
credentials, so this gate runs locally as part of the deploy ritual.

### Two-gold-set practice — dev set vs. cold holdout

`eval/fixtures/strict_gold_queries.yaml` + `strict_gold_labels.yaml` is the **inspectable
development set**: read it, reason about misses, add regression queries for every fix — this is
normal and expected.

A **separate, never-inspected holdout** is required whenever a generalization claim is being
made ("does this class of fix hold beyond the exact queries used to develop it?"). The holdout
must be:
1. Written and hand-labeled cold, before any fix informed by it.
2. Scored exactly once as a genuine out-of-sample check.
3. Retired to development data the moment its results are read — see
   `eval/fixtures/holdout_gold_queries.yaml`'s header for the canonical example (2026-07-25:
   designed as a holdout, scored once at a true cold 0.862, then 3 of its 24 queries drove real
   code fixes the same session — after that point it is honestly DEVELOPMENT DATA, not a holdout,
   and citing its post-fix 0.881 as a "generalization" number would be fabrication by omission).

**Never reuse an opened holdout as if it were still cold.** Once a holdout's results have been
read (even just to hand-label it), it has informed the session and any responsive fix — it must
be relabeled DEVELOPMENT DATA in its own file header, and a genuine next generalization check
needs a **new** query set this session has never inspected. This is why validation must never be
allowed to burn its own instrument: the whole value of a holdout number is that reading it comes
before, not after, the fixes it's meant to validate.

```bash
# Cold-checking generalization: write a NEW eval/fixtures/<name>_queries.yaml +
# <name>_labels.yaml that no fix this session has looked at, then:
python scripts/eval_strict.py --mode pipeline \
  --queries-path eval/fixtures/<name>_queries.yaml \
  --labels-path eval/fixtures/<name>_labels.yaml
```

### QA rule — proof must come from the live Cloud Run URL

After any GCS upload + service restart, verify by hitting the **deployed Cloud Run URL**, not
`localhost` and not a local server. A local index can diverge from GCS; local results prove
nothing about what production returns.

```bash
# Get a demo session and send a test query to the live service
TOKEN=$(curl -s -X POST https://asa-stylist-api-<hash>.a.run.app/demo/session \
  -H "Content-Length: 0" | python3 -c "import sys,json; print(json.load(sys.stdin)['session_token'])")

curl -s -X POST https://asa-stylist-api-<hash>.a.run.app/chat \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ${TOKEN}" \
  -d '{"message":"black dress for women","conversation_id":null}' \
  | python3 -c "import sys,json; d=json.load(sys.stdin); [print(i['prod_name'],'-',i['product_type']) for i in d['items']]"
```

Expected: items whose `product_type` is `"dress"` and whose names contain "Dress"/"Gown"/etc.
If shorts, sweatshirts, or jackets appear, the index is stale — re-upload and restart.

---

## Store registry, index builds and revision-pinned rollout (Wave 1b V3b)

Code is in; **nothing in this section has been published or created in the cloud.** Pieces that
need the NOT-YET-APPROVED cloud work are marked **[needs cloud]**. Everything else works today:
with `INDEX_BUILD_ID` unset the service loads the flat layout exactly as before.

**Rollout design (architect decision, replaces hot reload).** Each Cloud Run revision is pinned
to ONE index build through the env var `INDEX_BUILD_ID`. The new section "Revision-pinned
rollout" below is the active path. **In-process hot reload and `pointers/` are DEPRECATED:
DEPLOYED-OFF, default OFF (`INDEX_HOT_RELOAD`), no further work; the text about them below is
kept for history only and is marked as such.**

### Revision-pinned rollout (`INDEX_BUILD_ID`)

Design: a revision is pinned to a build id; the API loads THAT build at startup and reports it in
`/readyz`. Old and new instances run side by side during a rollout (Cloud Run revisions); no
instance ever holds two builds, and nothing is swapped in a running process.

```
gs://asa-demo-indices-stylemaitri-prod/
  unified/...                      legacy flat layout (fallback; unchanged)
  builds/<UTC timestamp>/          dense.faiss bm25.pkl bm25_article_ids.npy
                                   dense_article_ids.npy catalogue.parquet
                                   [clip.faiss clip_article_ids.npy] build_manifest.json
```

No pointer objects are needed. The daily refresh job (V3(c), see "Daily index refresh and index rollout" below) publishes
`builds/<id>/` (create-only) and then starts a rollout of a new revision pinned to `<id>` through
the deploy workflow: no-traffic tag, smoke on the tag URL (including the `/readyz` index id and
age), shift 100 %, post-shift check, automatic rollback to the previous revision (which is still
pinned to the previous build). A failed build or validation changes nothing in prod.

**Startup (env, all optional):**

| Variable | Meaning |
|---|---|
| `INDEX_BUILD_ID` | the build id (`^\d{8}T\d{6}Z$`, e.g. `20261115T020000Z`). Unset or blank: legacy flat layout, exactly as before. Malformed (`../x`, absolute, lower-case, too long): rejected, logged, legacy fallback; the raw value is never echoed |
| `INDEX_STORE_URI` | `gs://<bucket>[/prefix]` (production). `file:///<dir>` (a directory laid out like the bucket) is a **dev/test-only** build store; with it the flat layout is read from the local data dir, never from a bucket |

With a valid pin the lifespan downloads ONLY `builds/<id>/`: first `build_manifest.json`
(8 MiB cap), then exactly the files it lists. Every listed name must pass the verifier's
plain-file-name guard and be one of the seven known index files; each file is capped at 768 MiB
and the build at 1.5 GiB (the live build is about 0.57 GiB) before anything is downloaded, and
each file is fetched with its manifest size as the cap. **That cap is not a streaming cap**
(google-cloud-storage does not enforce a byte limit while it downloads). For the GCS source it is
three checks: the object's metadata size against the cap before the download; the download pinned
to the exact object generation that was inspected (`if_generation_match`, verified to exist in
the installed google-cloud-storage 3.17.1; `requirements.txt` only says `>=2.14.0`, so the
parameter is not verified against 2.14), so an object swapped after the check cannot be fetched;
and a comparison of the file size on disk with the inspected size afterwards, deleting the file on
a mismatch. Missing size or generation metadata is refused. (The publisher can only create
objects in the bucket, so a swap is not expected in the first place; the pin is defence in
depth.) The copy lives in a scratch directory
under the data dir and is deleted on EVERY outcome (success, failure, partial download): one build
in RAM, none on disk afterwards. It is verified (sha256, sizes, `total_items == vector_count ==`
catalogue rows `==` id-file lengths, per-store counts, every store in the registry, after loading
the FAISS vector counts and dimensions) and loaded into the single `IndexSnapshot`. No pointer
lookup, no listing, no background thread, never another build. A pin also switches the deprecated
pointer/hot-reload path off even when `INDEX_HOT_RELOAD=1`. The Shopify variant maps (cart links)
are not part of a build and are still fetched from the bucket, non-fatally, as on the flat path.

**Failure semantics.** A missing, corrupt or mismatched pinned build does NOT crash the instance
and does NOT serve a different build: it falls back to the flat legacy index (so it still serves),
logs ONE error line and fails readiness:

```
index_pin_failed pinned_build_id=<id> code=<code> reason=<internal reason token> exc=<exception class name>
```

`code` comes from a fixed list (`src/retrieval/pinned_build.py: PIN_REASONS`): `id_invalid`,
`no_source`, `not_found`, `source_error`, `too_large`, `manifest_invalid`, `integrity`
(missing file, size or sha256), `inconsistent` (counts, stores, vector count, dimension, build id),
`load_failed`, `build_mismatch`.

**Readiness mapping (`/readyz`).** The `index` block carries `pinned_build_id`, `loaded_build_id`,
`source` (`build`, `legacy` = nothing pinned, `legacy-fallback` = pinned build could not be
loaded), `built_at`, `age_hours`, `items_built` (manifest total, includes non-public stores) and
`items_served` (public rows served). `checks.index` is:

| Situation | `checks.index` | HTTP |
|---|---|---|
| pinned and loaded | `ok (<build_id>, age Xh)` | 200 |
| nothing pinned | `legacy (no manifest)` | 200 |
| pinned, legacy served | `error: pinned build <id> not loaded, serving legacy (<code>)` | **503** |

`/canary` and `/canary/status` fail with assertion `index_pin_unloaded` ("pinned index build not
loaded") in the same situation, ahead of the result cache; `index_stale` (age over 36 h when a
manifest exists) is unchanged.

**What the smoke on the no-traffic tag URL must assert** (so a bad pin fails BEFORE the traffic
shift): `GET /readyz` is 200 (a pin that is not honoured is already a 503, so today's
`deploy_smoke.py` fails it), and additionally (V3c: `deploy_smoke.py --expect-build-id <id>`,
used by `deploy.yml` in rollout mode): `index.source == "build"`, `index.loaded_build_id == <id>`
and equals `pinned_build_id`, `index.age_hours < 36`.

**Verified locally** (2026-11-15; real FastAPI app and lifespan, real FAISS/BM25/parquet of the
live `unified` index copied read-only, 112,425 items / 89,407 public; the LLM client, the MiniLM
embedder and the CLIP warm-up are stubbed; build store = `file://` directory; Windows):

| Case | `/readyz` | `checks.index` | RSS after boot |
|---|---|---|---|
| `INDEX_BUILD_ID` = the build | 200 | `ok (20261115T020000Z, age 0.05h)`, source `build` | 1.869 GiB |
| pin names a missing build | 503 | `error: pinned build 20300101T000000Z not loaded, serving legacy (not_found)` | 1.646 GiB |
| one byte flipped in a build file | 503 | `error: pinned build 20261115T020000Z not loaded, serving legacy (integrity)` | 1.713 GiB |
| unset | 200 | `legacy (no manifest)`, source `legacy` | 1.651 GiB |

`/canary/status` was 200 (no `index_stale`) on the fresh build and 503 `index_pin_unloaded` in
both failure cases; the earlier flat+CLIP+graphs measurement was 1.872 GiB, so one build in RAM
costs the same as before (no second copy). **Not verified:** a real GCS download of a build and
Linux memory; both need the cloud.

**Memory.** One build per instance: the steady state equals the flat layout plus the CLIP index,
about 0.22 GiB (measured, see the PR table). The 3.75 GiB swap analysis below does not apply to
this design (there is no swap and no second snapshot in one process); old and new instances are
separate Cloud Run instances with their own 4 GiB.

### Build-manifest tool

```
python scripts/ops/make_build_manifest.py --index-dir <dir with the index files> \
    [--build-id 20261115T020000Z] [--previous <previous build dir or manifest>] \
    [--git-sha <sha>] [--built-at <ISO 8601; no offset = UTC>] [--overwrite]
```

Writes `build_manifest.json` next to the files. Everything it asserts is derived from the files
(per-store counts from the catalogue `store` column, vector counts and dimensions from the FAISS
files, sha256 and size per file); `--git-sha` defaults to `GIT_SHA` or `GITHUB_SHA`; `--build-id`
defaults to UTC now. With `--previous` it records the lineage and the +-30 % count-gate result in
`validation.count_delta_pct`. It then re-verifies the result with the loader's own verifier and
refuses (`REFUSED: ...`, exit 1, nothing written) on any inconsistency: missing or half a set of
files, a store outside the registry, counts that disagree, a failed gate, a malformed build id, an
existing manifest without `--overwrite`. Local only: no network, no cloud.

### History: why in-process hot reload is off (DEPRECATED; the swap analysis no longer applies)

Measured with `scripts/ops/measure_index_swap_memory.py` on read-only copies of the live
`unified` index (112,425 items; public view 89,407) plus its CLIP index, real faiss/numpy/pandas,
embedding models stubbed (no torch). Windows working set, so absolute values on Linux differ a
little; the shape does not.

| Step | RSS | vs 4 GiB limit |
|---|---|---|
| baseline after imports (no index) | 0.136 GiB | |
| A only (index + public catalogue + CLIP + both graphs) | 1.872 GiB | 46.8 % |
| A held while B loads and compiles (peak of the swap) | 3.226 GiB | 80.7 % |
| same, plus the 0.531 GiB download resident on the memory-backed `/tmp` (worst case) | 3.757 GiB | 93.9 % |
| after dropping A and `gc.collect()` | 2.047 GiB | 51.2 % |

These numbers EXCLUDE the MiniLM and CLIP model weights, torch and the rest of the service. The
real service is already at 0.68 to 0.79 of its 4 GiB (hourly p99 of
`run.googleapis.com/container/memory/utilizations`, `asa-stylist-api`, 7 days to 2026-11-14,
read-only query). **Adding a second snapshot (+1.35 GiB measured) to that puts the swap at about
4.1 to 4.5 GiB, over the limit, before counting the temp download.** The in-process swap as
designed does NOT fit in 4 GiB. Per-snapshot cost by component (second run, `measure_index_parts_memory.py`): catalogue frame 0.75
GiB, BM25 0.59 GiB, dense 0.18 GiB, CLIP 0.23 GiB. Until the architect decides, leave
`INDEX_HOT_RELOAD` unset.

#### Options, NOT IMPLEMENTED (for the architect)

None of these exists in code; peaks are ESTIMATES, not measurements.

1. **Drop-then-load.** Download and validate to `/tmp` while serving the old snapshot; then drop
   the old snapshot (release); load the new one from `/tmp`; delete `/tmp`; swap; hold new
   requests on a lock for the few seconds the load takes (about 4.5 s measured for load plus graph
   compile). ESTIMATE of peak: steady + the build resident on `/tmp`, about 0.53 GiB. On the
   live service (2.7 to 3.2 GiB steady) that is about 3.25 to 3.73 GiB (81 to 93 % of 4 GiB),
   under the limit but with only about 0.27 to 0.75 GiB margin; requests wait during the load.
2. **Replace the instance** instead of swapping in place (the earlier proposal): no second
   snapshot in one process, at the cost of a cold start per refresh.
3. **More memory** on the Cloud Run service (cost NOT MEASURED).
4. **Smaller snapshots:** drop unused catalogue columns or use categorical/arrow dtypes (frame is
   0.75 GiB), replace the BM25 pickle with a compact sparse structure (0.59 GiB), mmap the FAISS
   indexes, publish public-only builds (about 0.795 times the items, linear ESTIMATE).
5. **Memory guard:** refuse to start a reload when projected memory exceeds a threshold.

### Store registry (`src/config/store_registry.py`)

One record per store: `slug`, `display_name`, `domain`, `source_type` (`shopify` or
`static_dump`), `public`, `refresh_enabled`, and the feed URL pattern
(`https://<domain>/products.json?limit=250&page={page}`). `tests/test_store_registry.py` fails if
it disagrees with `STORE_CONFIG` or if a store of the live index (`tests/fixtures/indexed_stores.json`)
is missing.

- `public`: true for exactly the 38 refreshable Shopify stores. Myntra and Flipkart (static
  dumps), bhasinbrothers (feed 404) and priyaasi (feed unverified) are `public=False`: they stay
  in the index for local development and evals but never reach a user (search, outfit, compare,
  image anchor, item lookup, store counts). Unknown stores fail closed (hidden).
- `refresh_enabled`: the per-store OPT-OUT. Set it to `False` (one-line PR) to stop the refresh job
  fetching a store, for example at the store's request. It does not hide the store; set
  `public=False` as well to remove it from users immediately.
- `INCLUDE_NON_PUBLIC_STORES=1` disables the public filter for local development and evals.
  Default (unset) is public only. **Deploying this change alone removes the four non-public
  stores (23,018 of 112,425 items, 20.5 %) from users even on the legacy flat index.**
- Feed etiquette for the refresh job (V3c): at most 1 request per second per domain,
  `User-Agent: StyleMaitriFeedFetcher/1.0 (+<contact>)` via `feed_user_agent()` (a contact address
  is a required argument: **GG to supply one**), robots.txt honoured, HTTP 429 and `Retry-After`
  honoured, opt-out via `refresh_enabled`.

### Layout and manifest

```
gs://asa-demo-indices-stylemaitri-prod/
  unified/...                      legacy flat layout (fallback; unchanged)
  builds/<UTC timestamp>/          dense.faiss bm25.pkl bm25_article_ids.npy
                                   dense_article_ids.npy catalogue.parquet
                                   [clip.faiss clip_article_ids.npy] build_manifest.json
  pointers/<UTC timestamp>.json    DEPRECATED (hot reload only; not needed, not read by a pin)
```

`build_manifest.json`
(schema: `docs/build_manifest.schema.json`, model: `src/retrieval/build_manifest.py`) carries
`build_id`, `built_at` (UTC), `git_sha`, `schema_version`, per-store counts and source-feed
timestamps, `total_items`, `vector_count`, `dense_dim` (384) and `clip_dim` (512), every file with
`sha256` and size, a `validation` block (count delta, schema ok, Buy-link sample) and
`previous_build_id`. The loader refuses a build unless: every file exists with the listed size and
hash, `total_items == vector_count == sum(store counts) ==` catalogue rows `==` id-file lengths,
per-store counts match the catalogue, every store is in the registry, items are within +-30 % of
the build being served (hot reload only; a pinned startup has no previous build to compare with:
the gate runs in `make_build_manifest.py --previous` at publish time), and after loading the FAISS
index holds `total_items` vectors of the manifest's dimension. **[needs cloud]** the publisher
identity and the first `builds/<id>/` do not exist yet.

### Index age: `/readyz` and `/canary/status`

`/readyz` returns `index` (`pinned_build_id`, `loaded_build_id`, `source`, `build_id`, `layout`,
`built_at`, `age_hours`, `stores`, `items_built`, `items_served`, `items`, `reload`) and
`checks.index`. `items_built` is the manifest total
(includes non-public stores; `items` is kept as an alias); `items_served` is the public rows
actually served. A flat index with no manifest reports `legacy (no manifest)`.
Readiness never fails on index AGE; it fails only when a pinned build is not the one being served
(see "Readiness mapping" above). `/canary/status` (and `/canary`) fail with assertion
`index_stale` ("index older than 36 h") when the age exceeds 36 h; the check runs before the
canary result cache. It is **enforced only when a manifest exists**, so the transition does not
alert on today's legacy index. `INDEX_FRESHNESS_STRICT=1` makes a missing manifest fail too: set
it after the first build is live.

### Hot reload (`src/retrieval/index_reload.py`) - DEPRECATED, DEPLOYED-OFF

Superseded by the revision-pinned rollout above; kept in the code as-is, default OFF, no further
work, never combined with a pin. Description kept for history. When enabled
(`INDEX_HOT_RELOAD=1`; off by default), a daemon thread checks `pointers/` every
`INDEX_RELOAD_INTERVAL_S` (default 900, minimum 60). On
a new newest pointer it downloads the build to a fresh temp dir under `/tmp` (not `/app/data`;
deleted in `finally`), verifies it, loads a new snapshot (agent graphs compiled around the new
retriever, embedding model reused), re-checks vector count and dimension, runs a smoke search,
swaps the single snapshot reference atomically and drops the old one. In-flight turns finish on
the snapshot they started with. At startup the newest build is loaded instead of the flat layout;
no pointer, or any load failure, falls back to the flat layout.

| Switch | Meaning |
|---|---|
| `INDEX_HOT_RELOAD` | **opt-in, default OFF.** `1` enables BOTH the thread and the startup pointer lookup; unset, `0` or anything else = off (flat layout, behaves as before V3b). Do not enable until the architect decides (memory, see above) |
| `INDEX_RELOAD_INTERVAL_S` | check interval, default 900, floor 60 |
| `INDEX_FRESHNESS_STRICT` | see above |
| `INCLUDE_NON_PUBLIC_STORES` | see above |

Failure modes: ANY failure (download, hash, size, counts, dimension, registry, count gate, load,
smoke, exception) keeps the current snapshot, logs ONE warning and backs off to 2x, 4x, ... the
interval, capped at 1 h. Reloads are single-flight. Log lines to search (Cloud Logging, text
payload):

- `index_reload_swapped build_id=... previous_build_id=... items=...`
- `index_reload_failed reason=<code|ExceptionType> build_id=... attempt=<n> next_check_s=<s> detail=...`
- `index_startup loaded build_id=...`, `index_startup_fallback reason=...`, `index_hot_reload started`

`reason` codes: `file_hash`, `file_size`, `file_missing`, `unlisted_file`, `manifest_missing`,
`manifest_invalid`, `manifest_schema`, `count_mismatch`, `count_gate`, `store_unknown`,
`vector_count`, `dim_mismatch`, `clip_mismatch`, `build_id_invalid`, `build_id_mismatch`, `smoke`,
`source`. `/readyz` `index.reload` shows the last outcome, last check and swap times and the
consecutive failure count.

Not covered by the snapshot: the Shopify variant maps (`data/processed/shopify_variants`,
process-lifetime cache in `cart_links.py`) stay on the bucket; a build's CLIP index is used
for image search when the build has one.

### Rollback **[needs cloud]**

Rollout rollback is a traffic move to the previous revision, which is still pinned to the previous
build (`gcloud run services update-traffic ... --to-revisions <PREVIOUS>=100`, see "Rollback" under
CI/CD); `deploy.yml` does it automatically after a post-shift failure. The old pointer-deletion
rollback applied only to the DEPRECATED hot reload.

### Answers for the architect

Read from `.github/workflows/deploy.yml` and `scripts/ops/*.py` at this branch; analysis only, NO
change to `deploy.yml` in this change. Nothing here was run against the cloud.

**(a) How the parity check treats the index env var.** The step "Assert new revision kept prod
config" (`deploy.yml:203-229`) builds the same view of the serving revision (`rev-prev.json`) and
the new one (`rev-new.json`) and diffs them:

```
view() {                                                          # deploy.yml:209-218
  jq -S '{
    env: (.spec.containers[0].env | sort_by(.name)),
    limits: .spec.containers[0].resources.limits,
    concurrency: .spec.containerConcurrency,
    timeout: .spec.timeoutSeconds,
    serviceAccount: .spec.serviceAccountName,
    maxScale: .metadata.annotations["autoscaling.knative.dev/maxScale"]
  }' "$1"
}
...
if ! diff -u cfg-prev.json cfg-new.json; then                     # deploy.yml:221-224
  echo "::error::new revision differs from the serving revision in env/secrets/cpu/memory/maxScale/SA ..."
  exit 1
fi
```

The whole `env` array (names, values, secret references) is compared, so **today a differing
`INDEX_BUILD_ID` FAILS the step** (exit 1, nothing shifted). A rollout therefore needs a change
(not made here): `INDEX_BUILD_ID` may differ only when the workflow was started with the expected
new id, and must then equal that id on the new revision; on a code deploy it must be unchanged.
Minimal shape:

```
# workflow_dispatch input `index_build_id` (empty = ordinary code deploy), exported as EXPECTED_ID
# deploy step: add  ${EXPECTED_ID:+--update-env-vars INDEX_BUILD_ID=$EXPECTED_ID}
view() { jq -S '{ env: (.spec.containers[0].env | map(select(.name != "INDEX_BUILD_ID")) | sort_by(.name)),
                  limits: ..., concurrency: ..., timeout: ..., serviceAccount: ..., maxScale: ... }' "$1"; }
pin() { jq -r '[.spec.containers[0].env[]? | select(.name == "INDEX_BUILD_ID") | .value][0] // ""' "$1"; }
if [ -n "$EXPECTED_ID" ]; then
  printf '%s' "$EXPECTED_ID" | grep -Eq '^[0-9]{8}T[0-9]{6}Z$' || exit 1
  [ "$(pin rev-new.json)" = "$EXPECTED_ID" ] || exit 1      # must equal the id the run was started with
else
  [ "$(pin rev-new.json)" = "$(pin rev-prev.json)" ] || exit 1   # code deploy: pin inherited unchanged
fi
```

All other env vars stay inside the strict diff. **Code deploys keep the pinned build:** the deploy
step (`deploy.yml:191-196`) passes `--image`, `--region`, `--project`, `--no-traffic`, `--tag`,
`--min-instances=0`, `--cpu-boost`, `--quiet` and NO `--set-env-vars`, `--update-env-vars`,
`--remove-env-vars` or `--clear-env-vars` (grep over `.github/workflows` and `scripts/ops`: no
occurrence), and the comment at `deploy.yml:179-183` states that env/secrets are deliberately not
passed and are inherited from the template. A bare `gcloud run deploy --image` keeps the service
template's env vars, so the new revision keeps the pinned id (the parity step, with the shape above,
asserts it). UNVERIFIED against the cloud: inheritance is stated by the workflow's own comment and
gcloud's documented behaviour, not observed in this session.

**(b) Daily LLM calls added by the rollout smoke** (`scripts/ops/deploy_smoke.py`,
`api/routes/health.py:160`). Tag-URL smoke (chat on): `GET /api/brand` 0 calls; `GET /readyz`
(`deploy_smoke.py:120`) 1 LLM probe (`_llm_probe_cache`, 60 s TTL, failures cached, so the one
retry of a failing GET at `deploy_smoke.py:90-100` adds none); `POST /demo/session` 0; `POST /chat`
2 measured calls (`deploy_smoke.py:14-20`). That is 3 calls. Main-URL smoke (`--no-chat`):
`/readyz` 1 probe. **Per rollout: 4 calls = 4 x 1,343 = 5,372 tokens** (1,343 = measured p50
1,219 in + 124 out per call, `docs/ops/canary-budget.md` section "Inputs", row "Earlier measurement"; the `/readyz` probe uses
`max_tokens=1`, so this overstates it). **At 1 rollout/day: 4 requests/day = 0.40 % of the 1,000
RPD and 5,372 tokens/day = 2.69 % of the 200,000 TPD** (TPD is UNVERIFIED per
`canary-budget.md` section "Limits compared against"). The tag-URL part alone is 3 calls, 4,029 tokens (2.01 % TPD). Ordinary
code deploys run the same smoke and share this cost; the calls are on top of the canary stack in
`canary-budget.md`.

**(c) Revision cleanup today, and a "keep the last 5 revisions" step.** `deploy.yml` never deletes
a revision: it removes only the `c-<sha7>` traffic TAG (`gcloud run services update-traffic
--remove-tags`, `deploy.yml:243-250` after a pre-shift failure and `286-293` after success), and
`scripts/ops/` has no revision command (grep for `revisions delete` and `revisions list`: none).
The only cleanup is for IMAGES: the Artifact Registry policy `scripts/ops/ar_cleanup_policy.json`
(keep newest 2, keep tags `live` and `prev`, delete the rest after 1 hour; see `docs/ops/storage-hygiene.md`),
pinned by `deploy.yml:333-338`. A keep-5 step would: `gcloud run revisions list --service
asa-stylist-api --region asia-south1 --project stylemaitri-prod-260813 --format=json` (needs
`run.revisions.list`), exclude every revision in `status.traffic` (serving, tagged) and the
rollback target, sort the rest by `metadata.creationTimestamp` descending, keep 5, and for each of
the others run `gcloud run revisions delete <REV> --region ... --project ... --quiet` (needs
`run.revisions.delete`). Role: the deployer holds `roles/run.developer` on the SERVICE
(`scripts/ops/setup_deploy_iam.sh:234-245`); revisions are child resources of the service and I
believe the role includes `run.revisions.delete` and `run.revisions.list`, but this was NOT
verified (no cloud call allowed here). Check with `gcloud iam roles describe roles/run.developer
--format="value(includedPermissions)" --account=<owner>` and look for `run.revisions.delete`.
Interplay to decide first: the image policy keeps only the newest 2 images plus `live`/`prev`, so
a revision kept by a keep-5 step can point at an image the registry has already deleted (it could
no longer start new instances); index-only rollouts reuse the same image, code deploys do not.

**(d) Rights needed to update the env var.** `gcloud run deploy --update-env-vars` and `gcloud run
services update --update-env-vars` both read the service and write a new template through the Cloud
Run Admin API, i.e. `run.services.get` plus `run.services.update` (the same call that already
creates the tagged revision at `deploy.yml:191`; `--no-traffic --tag` is also a `services.update`),
and `iam.serviceaccounts.actAs` on the revision's runtime SA, already granted as
`roles/iam.serviceAccountUser` (`setup_deploy_iam.sh:249` and `317`). A plain-value env var touches
no secret, so no Secret Manager right is involved. `run.services.get`/`run.services.update` belong
to `roles/run.developer`; `run.services.setIamPolicy` (admin only) is NOT needed. The pipeline
already depends on `run.services.update` for `gcloud run services update "$SERVICE" --min=0`
(`deploy.yml:273`). So **no new right is needed**. UNVERIFIED: the role's permission list was not
read from the cloud, and `DEPLOY.md` (Interaction with deploy.yml / "Unverified until the first real
deploy") still records that a service-scoped `run.developer` has not been proven for `gcloud run
deploy`; the same caveat covers this change.

### Daily index refresh and index rollout (Wave 1b V3c)

**Status: code and workflows are in; NOTHING has run against the cloud, a real feed or a real
workflow runner.** Everything marked UNVERIFIED below is a statement about gcloud/GitHub behaviour
that only the first real run can confirm. The architect's decisions are implemented as written:
pinned builds, create-only publish, rollout through the existing deploy machinery, hot reload off.

```
catalogue-refresh.yml (workflow_dispatch only; the daily schedule is a later PR)
  seed       master only: previous state from the private Hugging Face copy (HF_TOKEN)   NO cloud identity
  build      fetch (delta_fetch, paced) -> build (incremental_build) -> export the        NO cloud identity
             served layout (state_to_build_dir); refused sitemap drops rendered to issue.json
  publish    orchestrator gates (fetch gate, manifest, +-30 % total, per-store drop) ->   publisher SA
             create-only upload of builds/<id>/ ONLY when publish=true (master; switched off for now)
  preflight  previous revision's pinned build still in the bucket (else refuse + alert)  deployer SA (Cloud Run read)
                                                                                         + publisher SA (bucket listing)
  rollout    deploy.yml, index_build_id=<id>: same image, new revision pinned to <id>,   deployer SA (unchanged rights)
             no-traffic tag -> smoke on the tag URL (/readyz: source=build,
             loaded_build_id==<id>, age_hours<36) -> shift 100% -> post-shift check
             -> automatic rollback to the previous revision (pinned to the previous build)
  retain     only after a successful rollout: customTime=now on builds beyond the 3      deployer (read) + publisher (update)
             newest that no revision references (re-checked against Cloud Run right
             before each write); the bucket lifecycle rule deletes them 1 day later
             (the publisher cannot delete)
  alert      publish=true runs only: any failed job -> ONE issue "StyleMaitri index      issues: write only
             refresh is failing"; refused sitemap drops -> ONE issue "prod-alert:
             catalogue refresh refused the sitemap drop" (label prod-alert)
```

How the two lines of work were merged (what was kept, what was dropped, why):
`docs/ops/catalogue-refresh-integration.md`. Rules of the fetch/build half:
`docs/ops/incremental-build-rules.md`.

| Piece | File | Tests |
|---|---|---|
| polite feed fetcher (library under `delta_fetch`) | `scripts/ops/refresh_feed.py` | `tests/test_refresh_feed.py` |
| paced delta fetch, sitemap-drop evidence | `scripts/ops/delta_fetch.py` | `tests/test_delta_fetch*.py`, `tests/test_sitemap_child_evidence.py` |
| incremental builder, large-drop rule | `scripts/ops/incremental_build.py`, `src/refresh/` | `tests/test_incremental_*.py` |
| state -> served layout; seed from the newest build | `scripts/ops/state_to_build_dir.py`, `seed_from_bucket.py` | `tests/test_state_to_build_dir.py`, `tests/test_seed_from_bucket.py` |
| create-only build store | `scripts/ops/refresh_store.py` | `tests/test_refresh_store.py` |
| orchestrator (gates, create-only publish, exit codes, summary) | `scripts/ops/refresh_index.py` | `tests/test_refresh_index.py` |
| alert lifecycle (reuses `canary.py`'s prod-alert machinery) | `scripts/ops/refresh_alert.py` | `tests/test_refresh_alert_and_workflow.py` |
| retention | `scripts/ops/expire_builds.py` | `tests/test_expire_builds.py` (incl. the 10-day simulation) |
| parity (pin + docs flag), smoke index assertions | `scripts/ops/check_parity.py`, `deploy_smoke.py` | `tests/test_check_parity.py`, `tests/test_deploy_smoke.py` |
| preflight | `scripts/ops/rollout_checks.py` | `tests/test_rollout_checks.py` |
| workflow structure | `.github/workflows/{catalogue-refresh,deploy}.yml` | `tests/test_rollout_workflows.py`, `tests/test_refresh_alert_and_workflow.py` |

**One-time setup (GG).** The publisher identity does NOT exist yet: create
`stylemaitri-index-publisher` (custom role `indexPublisher`: objects create/get/list/update on
`asa-demo-indices-stylemaitri-prod`, no delete) and bind it to the `github-deploy-pool` provider for
this repo's `refs/heads/master`. Until then every job that needs it fails with an explicit message and
nothing falls back to another identity. No repo variables are needed (the old `REFRESH_BUILD_CMD` and
`REFRESH_ENABLED` are gone with the schedule).

**Run it by hand.** `gh workflow run catalogue-refresh.yml` is a DRY RUN (`publish=false`, the
default): fetch, build, export, validate, artifacts only; no cloud write, no rollout, no alert. On a
branch the gates run against an empty store (count gates skipped: plumbing only). On master it reads the
private Hugging Face copy (seed and previous manifest; secret `HF_TOKEN`), never the bucket:
`docs/ops/ci-index-cost.md`. `-f publish=true` is refused until a published build also reaches that copy.
Resume a partial crawl with `-f prev_run_id=<run id>`.

**What a failed refresh looks like.** A red run; the step summary shows the JSON summary
(`ok`, `stage`, `exit_code`, `failure.code`, per-store statuses); one open issue titled
`StyleMaitri index refresh is failing` (label `prod-alert`) is opened or commented on, and closed by
the next green run. Prod is untouched by a failed refresh, validation or publish. Exit codes: 0 ok,
2 usage/config, 3 fetch gate (fewer than half the stores fresh), 4 build (build id not newer, missing build dir), 5 validation (per-store drop > 50 % for stores with >= 20 items, the
existing +-30 % total gate, an unreadable previous manifest), 6 publish (create-only refusal).
A failed rollout alerts too; `deploy.yml` has already rolled traffic back and restored the template
pin (below).

**Feed etiquette** (`refresh_feed.py`, limits in `store_registry.py`): at most 1 request/s per
domain (robots.txt fetches count), User-Agent `StyleMaitriRefresh/1.0 (+https://github.com/gaurav-gandhi-2411/agentic-shopping-assistant)`,
robots.txt honoured (Disallow, Crawl-delay; unreadable robots = store stopped), 429 with a short
`Retry-After` waited once, otherwise the store stops; a challenge page, 403 or 503 stops the store
at once; `refresh_enabled=False` is never contacted. **There is no curl TLS-fingerprint fallback**
(unlike `scripts/download_shopify.py`): evading a block is not polite. Stores that needed it
(rathore, bhasinbrothers, blissclub, silvertraq per that script's notes) will report `challenge` or
`http_error` and are CARRIED OVER from the previous build, never half-refreshed. The refresh job
needs a contact address in the User-Agent only via that fixed URL; GG may prefer an e-mail.

**Rollback.** Automatic: any failed gate before the shift only removes the tag; any failure after
the shift sends 100 % back to the previous revision (still pinned to the previous build). Because a
rollout writes `INDEX_BUILD_ID` into the service TEMPLATE, a failed rollout also restores the
template's previous value (otherwise the next ordinary code deploy would inherit the failed build;
`check_parity.py` would fail that deploy loudly). Manual: `gcloud run services update-traffic
asa-stylist-api --to-revisions <PREVIOUS>=100 --region asia-south1 --project stylemaitri-prod-260813`.
That only works while the previous revision's build still exists (see Retention); the rollout's
preflight refuses to start when it does not.

**Retention.** After a successful rollout: keep the 3 newest builds and every build named by ANY
revision that exists (serving or not, tagged or not, any age, any container, any env value that
contains a build id such as `INDEX_STORE_URI=.../builds/<id>/`) and by the service template; set
`customTime=now` once on the rest; the bucket rule (`daysSinceCustomTime >= 1` under `builds/`)
deletes them. The service and all revisions are re-read from Cloud Run immediately before EACH
write (deployer access token via env, publisher storage identity unchanged); a failed or empty
re-read, `valueFrom`/`envFrom` on a variable that could name a build, or an empty revision list
marks nothing and fails the job; so does a stub revision or template (no containers, or a first
container without env vars), which would otherwise read as "references nothing". Known limit: a
well-formed 200 revision list that silently omits an untagged 0 % revision (no `continue` token)
cannot be detected; the backstops are the traffic/tag check, the template check and the 1-day
delay (asserted by a test). Bucket soft delete stays OFF (zero-cost rule, architect decision
2026-12-20): this rule plus the 1-day delay is the protection. A build
is marked only once (re-marking daily pushed its deletion back forever; found by the simulation test,
now a regression test). A marked build cannot be un-marked (GCS lets customTime only increase), so a
manual rollback to a revision older than the 3 newest builds is not supported once the 1 day passes.
A refresh that fails for 10 days sets nothing and deletes nothing: serving build and the 3 newest
survive (simulation).

**Marked-build gap (verifier MED-2), closed except for a timing window (operating note b).** Retention never re-examines a build that already
carries a customTime, so rolling out such a build (`deploy.yml` by hand, or `index_build_id` from
`catalogue-refresh.yml`) would pin a revision whose build the lifecycle rule deletes within a day.
Two layers now: (1) `deploy.yml`'s `index-preflight` job (index rollout mode, both triggers; the
deploy job `needs` it, so it runs before any deployer auth or Cloud Run command) runs
`scripts/ops/check_build_usable.py` as the read-only CI index reader (`WIF_PROVIDER` /
`WIF_SERVICE_ACCOUNT`, `roles/storage.objectViewer`, passed explicitly by `catalogue-refresh.yml`)
and refuses a build that is missing, has no `build_manifest.json`, or has a customTime on ANY
object; any read or auth error, an empty listing or a missing reader secret also fails (nothing is
deployed). (2) Safety net in `expire_builds.py`: a referenced build that already carries a
customTime (snapshot or fresh read) is reported in `marked_but_referenced` and, with `--apply`,
rescued by moving its customTime forward to 2100-01-01 (the only direction GCS allows), and the run
exits 5 so the `alert` job opens an issue. A rescued build is kept until an owner removes it by
hand (it is not reported again). Soft delete stays OFF (zero-cost rule); this rule plus the
1-day customTime delay is the protection. Verified live on 2026-12-20 on the probe object
`_probe/customtime-probe-20261220.txt`, set by the owner account because the owner cannot
impersonate the publisher. GCS accepted `customTime=2100-01-01T00:00:00Z`, and a later attempt to
set 2099-01-01 was refused with `HTTP 400: Custom time cannot be decreased`. The probe object stays in
place: there is no lifecycle rule outside `builds/`, and an owner may delete it.

Operating notes. (a) Use "Re-run all jobs" for an index rollout: GitHub reuses an old `success` of
`index-preflight` when only `deploy` is re-run, so `deploy`'s first step compares the attempt the
preflight ran in with the current one and fails with an error if they differ. For a rollout started
by `catalogue-refresh.yml`, "Re-run all jobs" crawls the stores again and publishes a new build; to
roll out the build already published, dispatch `deploy.yml` with `index_build_id` set to it. (b) There
is a narrow window between the preflight and the creation of the revision, and a build marked inside
it is not reliably rescued: retention runs only after a successful publish and rollout, there is no
schedule today, and even a daily run would come about 24 h later, which races the 1-day delay. In
this window the rescue is best-effort, not a guarantee. So do not start a manual index rollout while
a `catalogue-refresh` run is in progress (the concurrency groups `deploy-prod` and
`catalogue-refresh` differ, so nothing stops the overlap), and after a manual rollout of an old build
check that its objects carry no customTime.
(c) A rescued build (customTime 2100) is refused by the preflight by design: roll it out by hand only
after an owner has checked it. (d) `set_custom_time` skips objects already at or beyond the target (GCS
refuses a decrease), so a half-rescued build cannot crash retention. (e) Exit code 5 of
`expire_builds.py` also means: the fresh Cloud Run read failed while a build was on the delete path
(marked, before 2100), so a reference could not be ruled out.

**Revisions and Artifact Registry.** No workflow deletes a Cloud Run revision: deletion is a manual GG step.
`deploy.yml`'s `revision-count` job (after a successful deploy or rollout) runs a read-only `gcloud run revisions list`
and opens/updates one `prod-alert` issue above 500 revisions (Cloud Run's cap is 1000; logic in `scripts/ops/revision_alert.py`);
it needs `run.revisions.list` on the deployer (role `run.developer` on the service: UNVERIFIED) and fails visibly, never as
"0 revisions", if it is missing. `scripts/ops/prune_revisions.py` prints the delete commands (`docs/ops/storage-hygiene.md`). The image policy
(`ar_cleanup_policy.json`: newest 2 + tags `live`/`prev`) is
independent: a kept revision can point at an image the registry already deleted (it could not start new instances).
Rollouts reuse the serving image, so after a rollout `prev` points at the same image as `live` and the image before
that loses its tag; only `live` and the immediate rollback revision are guaranteed.

**Cost.** Storage: about 5 resident builds x 0.46-0.57 GB = about 2.3-2.9 GB (3 newest plus up to 2
waiting out the 1-day delay, plus any revision-referenced build); price per GB-month NOT looked up.
LLM: one rollout adds the 4 calls from answer (b) above (about 2.7 % of the 200,000 TPD at 1 a day,
TPD UNVERIFIED). One extra Cloud Run revision per day (no instances while it has no traffic). GitHub
Actions minutes are free on a public repo; the build job has a 360 minute timeout, the publish job 60.

**Built since this section was first written.** The "no in-CI incremental builder" gap is closed:
the builder merged here (`delta_fetch` -> `incremental_build` -> `state_to_build_dir`) keeps the CLIP
vectors by carrying them over from the previous state (new items get CLIP TEXT vectors only; no image
is downloaded or embedded), and the previous state is the served build itself (`seed_from_bucket.py`).
Still not built: (1) the daily schedule and pause switch (a later PR); (2) the Buy-link sample check in
the manifest is still a placeholder; (3) UNVERIFIED: whether every offline enrichment step of the served
index (`patch_catalogue_f1`, `rebuild_index_from_enriched`) is reproduced by the builder's `prepare` step
(it replays normalize, adapt, religious-decor/no-description/dedupe and `_clean_brand_catalogue`); the
run-F comparison against the served catalogue (`compare_served_vs_state.py`) is the check.

**UNVERIFIED (first real run decides):** real feed behaviour; google-cloud-storage create-only
semantics (`if_generation_match=0` is the documented precondition; tested against a fake only);
WIF use of the publisher SA from this workflow and two `auth` steps in one job; `run.revisions.*`
rights; `gcloud run services update --no-traffic`; that `gcloud run deploy --update-env-vars` with an
unchanged image creates a new revision with inherited secrets intact (the parity step would catch a
difference before any traffic moves); a called workflow's `github.event_name` being `schedule`
(the job `if` relies on it); `shellcheck` was not run (actionlint without it checks only the
expression and structure level).

**Verifying the workflows without running them.** `actionlint` in a throwaway venv:
`python -m venv <tmp>; <tmp>/Scripts/pip install actionlint-py; <tmp>/Scripts/actionlint .github/workflows/*.yml`.
Manual dry-run plan: see "Run it by hand".

---

## Deploy Vercel frontend

**Recommended: `scripts/deploy-frontend.ps1`.** A manual `vercel --prod` leaves no record
anywhere of which git commit was actually live at a given deploy. The script wraps the
same command and adds three things a plain `vercel --prod` doesn't: it refuses to run if
`frontend/` has any uncommitted change, it parses the production URL out of vercel's own
output, and it appends `<timestamp> sha=<commit> url=<url> target=production` to
`reports/deploys.log` (committed and pushed) so every deploy has a provenance trail.

```powershell
pwsh scripts/deploy-frontend.ps1
```

The manual steps below are the ground truth the script wraps — useful for a one-off
deploy from a dirty tree during active iteration, or if the script itself needs
debugging.

```bash
cd frontend
vercel --prod
```

Set the six `NEXT_PUBLIC_*` environment variables (see table above) in the Vercel project
settings dashboard or via CLI before the final production deploy:

```bash
vercel env add NEXT_PUBLIC_SNITCH_BACKEND_URL   production
vercel env add NEXT_PUBLIC_MYNTRA_BACKEND_URL   production
vercel env add NEXT_PUBLIC_FLIPKART_BACKEND_URL production
vercel env add NEXT_PUBLIC_SUPABASE_URL         production
vercel env add NEXT_PUBLIC_SUPABASE_ANON_KEY    production
vercel env add NEXT_PUBLIC_BACKEND_URL          production
```

---

## Public landing page (`/`)

`/` is the working assistant for anonymous visitors (Wave 1b V2); sign-in is optional.

**Routes.** Public without a session (allow-list in `frontend/lib/publicPaths.ts`, used by
`frontend/middleware.ts`): `/`, `/robots.txt`, `/sitemap.xml`, `/login`, `/auth/*`, `/embed/*`,
`/pdp-demo/*`, `/look/*`, `/saved-looks`, `/opengraph-image`. Everything else (`/chat`,
`/dashboard`) still redirects an anonymous user to `/login`. A signed-in user hitting `/` or
`/login` goes to `/chat`. `/demo` and `/demo/chat` redirect to `/` (query string kept;
`next.config.ts`), except when `NEXT_PUBLIC_MULTI_BRAND=1` re-enables the shelved brand picker.
`robots.txt` allows `/` and disallows `/login /auth /chat /dashboard`; `sitemap.xml` lists `/`.

**Cold start (no keep-warm, no pinger).** The page creates its demo session on load
(`frontend/hooks/useDemoSession.ts`, `POST /demo/session`). A chip tap or message made before
the session exists is queued and sent when it is ready, so a visitor never taps twice. After
4 s of waiting (`frontend/hooks/useSlowStart.ts`) a skeleton and a plain "waking up, about a
minute" message appear; the request is never aborted before 150 s (the Cloud Run cold start
measured 49-80 s), then a friendly retry state is shown. Rate limit (`rate_limited`, with the
wait in human terms), daily cap (`demo_limit`), the LLM busy reply and a failed session start
each show a friendly notice (`frontend/components/landing/StreamNotice.tsx`); none shows a raw
error code.

**Where to change public copy.** Every user-visible string of the landing page (promise line,
occasion chips, meta/OG/Twitter text, slow-start, limit and busy messages, the sign-in nudge)
is in `frontend/lib/copy.ts`. Chip labels are also the exact queries sent. Do not use the
champagne colour for new text (2.49:1 on cream) and keep chips at 44 px minimum height.

**Optional sign-in.** Saving a look still works anonymously (demo token + localStorage); a
"Sign in" link appears only in the "Look saved" panel. The Google button on `/login` is hidden
unless `NEXT_PUBLIC_GOOGLE_AUTH_ENABLED=true`.

**Run the end-to-end test locally** (production build with stub origins baked in; Chromium is
installed on demand and never committed; nothing contacts the real backend):

```bash
npm --prefix frontend ci
NEXT_PUBLIC_BACKEND_URL=http://127.0.0.1:8099 NEXT_PUBLIC_SUPABASE_URL=http://127.0.0.1:54321 \
  NEXT_PUBLIC_SUPABASE_ANON_KEY=e2e npm --prefix frontend run build
npm --prefix frontend exec playwright install chromium
npm --prefix frontend run test:e2e
```

CI runs the same steps inside the `frontend` job.

**Measure Lighthouse (B2) locally.** Local numbers are an estimate of production (no CDN, no
real network, stubbed API); the production number is measured after deploy. Serve the build
above with `npm --prefix frontend run start -- -p 3100` plus any process that answers
`POST /demo/session` and `GET /api/brand` on `:8099`, then run three times and take the median:

```bash
npx lighthouse@13.6.0 http://127.0.0.1:3100/ --form-factor=mobile \
  --throttling-method=simulate --only-categories=performance --output=json \
  --output-path=./lh.json --chrome-flags="--headless=new --no-sandbox"
```

(`CHROME_PATH` can point at the Playwright Chromium.) Targets: Performance >= 85, LCP < 2.5 s,
CLS < 0.1.

---

## CORS configuration

Each Cloud Run service's `CORS_ORIGINS` env var must be set to the canonical Vercel URL:
`https://stylemaitri.vercel.app`. **Keep the value comma-free** — gcloud's `--set-env-vars`
treats every comma as an env-var separator, so a multi-origin string (e.g.
`https://stylemaitri.vercel.app,http://localhost:3000`) silently splits into two env vars
and corrupts the env block.

```bash
VERCEL_URL="https://stylemaitri.vercel.app"

for svc in snitch myntra flipkart; do
  gcloud run services update asa-${svc} \
    --region=asia-south1 \
    --update-env-vars="CORS_ORIGINS=${VERCEL_URL}"
done
```

There is no CI deploy path today (see "CI/CD" below) — `CORS_ORIGINS` is set directly on
each Cloud Run service via the `update-env-vars` command above.

---

## WebSocket auth ticket: out of the URL (two-release plan)

Cloud Run's platform request log records the full request URL (`httpRequest.requestUrl`), so a
`wss://.../chat/stream?ticket=<nonce>` connect persists the ticket there (the app-level
redaction only covers our own log lines). The ticket is single-use and expires after 60 s, but
it is still a credential in a log. The browser now offers it as a `Sec-WebSocket-Protocol`
entry instead (`new WebSocket(url, ["stylemaitri.ticket.v1", "<ticket>"])`); the server
selects only the marker and never echoes the ticket.

- **Release 1 (this PR).** Backend accepts the subprotocol path AND the old `?ticket=` and
  `?token=` paths (precedence: subprotocol, then `?ticket=`, then `?token=`; first present wins,
  no fall-through). The frontend connects with the subprotocol first; if the socket closes before
  it ever opened (an old backend that ignores subprotocols, so the browser aborts the handshake),
  it retries once with `?ticket=<fresh ticket>`. Vercel goes live minutes before Cloud Run
  finishes, so this window is expected, and during it clients use the URL path.
- **Release 2 (a LATER PR).** Remove the `?ticket=` and `?token=` paths from the backend and the
  `?ticket=` retry from the frontend, once the query below shows **zero** `url_ticket` connects
  for 48 consecutive hours after both services run Release 1. Do not remove the paths before
  that: a cached or not-yet-reloaded frontend still uses them.
- **Caveat.** While the old URL path exists, Cloud Run's platform request log still records any
  URL ticket. Release 1 stops new frontends from sending one but does not purge what is logged.
  In particular, a pre-open network failure on the first (subprotocol) attempt makes the frontend
  retry once with a freshly minted single-use 60 s ticket in the URL, so a URL ticket can still
  appear in Cloud Run's platform request log until the URL path is removed.

Every WS connection emits one INFO line carrying `ws_auth_path` (`subprotocol`, `url_ticket`,
`legacy_token`, `none` for no credential, `disabled` for dev verification-off) and `ws_auth_ok`.
`ws_auth_path` is the credential that was presented even when it was rejected, so a client still
on a deprecated path is counted whether or not its ticket was valid. No credential is logged.

Count URL-ticket connects over the last 48 h (Logs Explorer, or `gcloud logging read` with
`--freshness=48h`; the app logs JSON to stdout so fields land under `jsonPayload`):

```
resource.type="cloud_run_revision"
resource.labels.service_name="asa-stylist-api"
jsonPayload.ws_auth_path="url_ticket"
```

```bash
gcloud logging read 'resource.type="cloud_run_revision" AND resource.labels.service_name="asa-stylist-api" AND jsonPayload.ws_auth_path="url_ticket"' \
  --account=gaurav.gandhi1129@gmail.com --project=stylemaitri-prod-260813 \
  --freshness=48h --format='value(timestamp)' | wc -l
```

Expect a non-zero count right after Release 1 (cached frontends, the rollout window) falling to 0.
Also check `legacy_token` the same way before Release 2: it is the other path being removed.

---

## Events endpoint (`POST /events`)

Append-only look-interaction telemetry (the analytics funnel's write path). Code:
`api/routes/events.py`, `src/flywheel/events.py`.

**Contract.** `Authorization: Bearer <demo session token or Supabase JWT>` (same dependency as chat).
The stored `user_id` is the authenticated identity; a client-sent `user_id` is ignored. Unknown
top-level fields are ignored, not stored (the frontend sends `variant_id`/`variant_label` on
`variant_selected`; they are dropped today). Responses: `200 {"ok": true}`, `401`, `413` (body >
16 KB), `422` (loc/msg/type only, never the submitted value), `429` + `Retry-After`, `503
{"detail": "Event logging unavailable"}` when the insert fails (the frontend ignores the response).
With no DB engine configured the event is dropped and `ok: true` is returned (dev only).

**Limits.** `event_type` must be in `EVENT_TYPES`; `session_id`/`look_id`/`anchor_item_id` <= 128
chars; `anchor_category`/`occasion`/`brand` <= 64; `look_total_inr` 0..10,000,000; `filled_slots`
<= 20 flat dicts of <= 16 scalar keys (strings <= 128); `metadata` <= 16 scalar keys, <= 2 KB JSON;
validated payload <= 8 KB; raw body <= 16 KB (counted as it streams, so a missing or lying
`Content-Length` cannot bypass it).

**Rate limits** (in memory, per instance, 60 s sliding window, LRU-bounded, independent of the chat
limiters): `EVENTS_RATE_LIMIT_PER_IDENTITY_PER_MIN` (default 120), `EVENTS_RATE_LIMIT_PER_IP_PER_MIN`
(default 300), `EVENTS_RATE_LIMIT_MAX_KEYS` (default 10000). The IP limit runs before auth.

**Known trade-offs.**

- The per-IP events limiter runs before auth, so one abusive client can make its own NAT/IP's
  events 429 for 60 s. This is telemetry only, per instance, and the IP is the right-most
  `X-Forwarded-For` entry, so it cannot be aimed at another IP.
- Limits are per Cloud Run instance, not shared across instances.
- `variant_id`/`variant_label` sent by the frontend on `variant_selected` are not stored. Add them
  to `metadata` or to bounded fields when the Wave 2 funnel needs them.

**Adding an event type** (Wave 2 funnel): append the name to `EVENT_TYPES` in
`src/flywheel/events.py`. Nothing else: the route validates against it and
`styling_events.event_type` is free TEXT, so no migration. Every `EVENT_TYPES` entry is already
parametrised in `tests/test_events_endpoint.py`. To carry new fields, add them to `EventRequest`
with explicit bounds; scalar-only `metadata` (<= 2 KB) is available without a schema change.

**What is stored** (`styling_events`, migration 0005): `event_type`, `session_id`, `user_id`,
`look_id`, `anchor_item_id`, `anchor_category`, `filled_slots` (JSONB), `occasion`, `price_band`
(derived server-side), `brand`, `look_total_inr`, `metadata` (JSONB), `created_at`.

**Rollout.** No frontend change: `OutfitBoard.tsx` already sends the bearer token on every event
(only when a demo session token exists). A client without a valid or unexpired token now gets
`401` (telemetry loss only; `postEvent` swallows errors).

---

## CI/CD

Prod deploys now run from CI: `.github/workflows/deploy.yml` (added in W8; supersedes the
removed `deploy-demo.yml` and the local-script path above, whose defaults still point at the
retired `iconic-reactor-496423-m4` project). Production is `stylemaitri-prod-260813`,
`asia-south1`, service `asa-stylist-api`.

### Flow

1. Trigger: the `CI` workflow finishes `success` for a **push to `master`** (`workflow_run`), or
   a manual `workflow_dispatch` on `master`. Never PRs, forks or Dependabot. Serialised by
   `concurrency: deploy-prod` (no cancel-in-progress).
2. Fails closed unless a successful `CI` push run on `master` exists for the exact target SHA
   (checked via the Actions API for BOTH triggers, so a manual dispatch cannot deploy an untested
   commit). Skips (does not fail) if `master` has moved past that commit.
3. Captures the revision serving 100% now (the rollback target). Refuses to deploy if there is
   not exactly one.
4. Builds on the GitHub runner (free on a public repo; no Cloud Build) and pushes
   `asia-south1-docker.pkg.dev/stylemaitri-prod-260813/cloud-run-source-deploy/asa-stylist-api:<full-sha>`.
5. `gcloud run deploy --no-traffic --tag c-<sha7> --min-instances=0 --cpu-boost`. `--min-instances=0`
   is explicit because the service template still carries `minScale: 1`. cpu/memory/maxScale/
   env/secrets are not passed; a step diffs them against the serving revision and fails if they differ.
6. `scripts/ops/deploy_smoke.py` against the **tag URL only**: liveness, `/readyz`, `/demo/session`,
   one REST `/chat` ("black kurta set for haldi": non-empty answer and at least one product).
7. Shifts 100% to the new revision (`--to-revisions NEW=100`), then re-checks the main URL with
   liveness + `/readyz` only (`--no-chat`): no second chat call.
8. `gcloud run services update --min=0`, then asserts no serving or tagged revision has `minScale > 0`.
9. **Any failure (or cancellation) after step 7 starts rolls 100% back to the captured revision**
   and the job stays red.

### LLM calls per deploy (measured, not estimated)

- One `POST /chat` "black kurta set for haldi" made **2 LLM calls** (`src/agents/reranker.py:170`,
  `src/agents/graph.py:3993`). Method: in-process FastAPI `TestClient` against the real local unified
  index, a counting stub LLM, no network, all temp/profile roots redirected to scratch. The router LLM
  (`router.py:58`) was not consulted (deterministic fast-path handled the query) and no outfit rationale
  call (`outfit/rationale.py:446`, one per look) fired. Same count with the router stub forced to
  `outfit`. Details in `reports/w8-inventory-2026-11-03.md`.
  Reproduce (local tool, never run in CI; needs the local index and model cache):
  `python scripts/ops/count_llm_calls.py --scratch <empty dir you own>`
  (flags: `--scenario search|outfit`, `--repo-root`, `--hf-home`, `--index-dir`, `--message`).
- Static upper bound for a fresh single turn, if a query is LLM-routed or becomes an outfit:
  router (1 per agent iteration) + reranker (1) + respond (1) + 1 rationale per look.
- `/readyz` makes 0 LLM calls today and **1 once W4 (#77) lands**.
- So one deploy costs **2 measured LLM calls now** (the chat on the tag URL; `/readyz` and the whole main-URL
  check are 0). Once #77 lands, `/readyz` adds 1 on the tag URL and 1 on the main URL, so **4**. Re-measure
  after #77. Real providers may add retry/failover attempts on top of these logical calls, and the smoke
  retries a failing GET once.

### Required GitHub repo secrets (names only; new, not shared with CI)

| Secret | Value is |
|---|---|
| `GCP_DEPLOY_WIF_PROVIDER` | `projects/631709154646/locations/global/workloadIdentityPools/github-deploy-pool/providers/github-deploy-provider` |
| `GCP_DEPLOY_SERVICE_ACCOUNT` | `stylemaitri-deployer@stylemaitri-prod-260813.iam.gserviceaccount.com` |

Both are identifiers, not credentials. Auth is keyless WIF through a **dedicated pool**
`github-deploy-pool` whose only provider accepts just this repo at `refs/heads/master`. CI's own
`WIF_PROVIDER` / `WIF_SERVICE_ACCOUNT` (pool `github-pool`, owner-wide condition, used on PRs) stay
read-only on the index bucket and have no path to the deployer.

Why a separate pool and not a second provider in `github-pool`: an IAM `principalSet://...` binding
names a pool plus an attribute, so it matches the identities of every provider in that pool
([WIF docs](https://cloud.google.com/iam/docs/workload-identity-federation): custom attributes are used
in `principalSet://` bindings "to grant access to all identities with a certain attribute"). A deployer
bound on `github-pool` could be impersonated by any branch or PR token the owner-wide provider issues,
and through `serviceAccountUser` that reaches the runtime SA. Google also recommends
"a single provider per workload identity pool"
([best practices](https://cloud.google.com/iam/docs/best-practices-for-using-workload-identity-federation)).
`setup_deploy_iam.sh` ends with a check that the deployer SA policy references only `github-deploy-pool`
and exits non-zero otherwise. The check is exact: `roles/iam.workloadIdentityUser` on the deployer
must have exactly one member, the full principalSet
`principalSet://iam.googleapis.com/projects/631709154646/locations/global/workloadIdentityPools/github-deploy-pool/attribute.repository/gaurav-gandhi-2411/agentic-shopping-assistant`;
`allUsers`, any `user:`/`serviceAccount:`, any other `principal(Set)://`, the legacy pool, a wrong
project number, or an empty/blank policy are all errors (tested offline in `tests/test_setup_deploy_iam.py`
with a stub `gcloud`). The script also refuses to touch a pool or provider whose `state` is `DELETED`
and prints the `undelete` command instead.

Possible further hardening (NOT applied; the claim string has not been verified): additionally pin the
workflow with a `job_workflow_ref` condition on the provider so only `deploy.yml` on `master` can mint
tokens, not any workflow file in the repo at that ref.

### One-time setup (GG, as gaurav.gandhi1129@gmail.com)

```bash
DRY_RUN=1 bash scripts/ops/setup_deploy_iam.sh   # prints every mutation, changes nothing
bash scripts/ops/setup_deploy_iam.sh             # creates SA, bindings, pool+provider; AR cleanup in --dry-run
```

The script is idempotent. It activates nothing destructive: the Artifact Registry cleanup policy
(`scripts/ops/ar_cleanup_policy.json`: keep newest 2, ALSO keep images tagged `live` or `prev`,
delete the rest after 1 hour) is applied with `--dry-run`; the command to switch it on is
printed at the end.

**Step 7 never downgrades a live policy.** `set-cleanup-policies --dry-run` replaces the repo's mode,
so re-running the script after step 8 would silently put a live policy back into dry-run. Step 7
therefore first reads the repo (`gcloud artifacts repositories describe --format=json`) and applies
the dry-run policy only when there is no cleanup policy yet or the existing one is already dry-run.
With a live (non-dry-run) policy it prints `SKIPPED step 7` and changes nothing. If the repo cannot
be read (or the answer is not JSON) it fails closed: error and non-zero exit, no policy call. To
deliberately re-arm dry-run on a live repo, run with `FORCE_AR_POLICY_DRYRUN=1` (it still refuses
when the repo state is unreadable). The `cleanupPolicies` / `cleanupPolicyDryRun` field names are the
Artifact Registry API's; the script's parsing is covered by stub-gcloud tests only and has not been run
against the real repo.

Why the tag pin: a count-based keep cannot protect the serving image if a deploy pushes an image
that then fails a pre-shift gate and a later run pushes another (newest two = the two non-serving
images). The final deploy.yml step "Pin live and prev image tags" moves `live` to the new image and
`prev` to the previously serving image (both by digest) only after a fully successful deploy. It
runs after the rollback step, so a tagging failure turns the job red but never rolls back a healthy
deploy; the pins are then stale until the next deploy. The deployer's `roles/artifactregistry.writer`
on the repo should cover tag create/update (unverified until the first deploy runs the step).

**Activation order:** deploy first (the first deploy after this merge creates the tags), then apply
the policy. Before `--no-dry-run`, confirm `gcloud artifacts docker tags list <repo>/<package>` shows
`live` pointing at the digest of the serving revision; the printed step 8 commands do this.

**Unverified until the first real deploy:** the deployer gets `roles/run.developer` scoped to the
Cloud Run *service* (not the project). Whether that alone is enough for `gcloud run deploy` of an
existing service (some operation permissions are project-scoped) has not been tested. If the first
deploy fails with a `run.*` permission error, use the project-level fallback that is left commented in
`setup_deploy_iam.sh` step 2, and record the result here.

### Rollback

Automatic on post-shift failure or cancellation. Manual, any time (previous revision name is in the run summary):

```bash
gcloud run services update-traffic asa-stylist-api --to-revisions <PREVIOUS_REVISION>=100 \
  --region asia-south1 --project stylemaitri-prod-260813 --account=gaurav.gandhi1129@gmail.com
```

### Keep-warm and the canary monitor

The GitHub `keep-warm.yml` workflow was removed: GitHub does not honour sub-hourly crons reliably
(the 15-minute Uptime Alert actually ran with a median gap of 246 min), so it could not guarantee a
warm instance. The design was an external 5-minute pinger on the public
`GET /canary/status` (200 `{"status":"pass"}` / 503; keyword `"status":"pass"`); **as of 2026-11-25
nothing calls it** (UptimeRobot was declined; no workflow, script or deploy smoke hits it; keep-warm
is the Cloud Scheduler job `asa-keepwarm-healthz`, see `docs/ops/api-docs-switch.md`). One fresh run is
one rotating query, reused 90 min after a pass and 5 min after a fail, at most 3 runs/day per
instance. Staleness: when the cached result is older than its TTL a refresh is tried first (under
the cap, single-flight). If none can run, the last known result is served with
`X-Canary-Stale: true` and `X-Canary-Age-Seconds` only while it is at most 2 x its TTL old (a
last-known fail stays 503); older than that, or on a fresh instance with no result and no run
possible, the body is `503 {"status":"stale"}` (this replaced the earlier `{"status":"unknown"}`).
A pass older than 2 x TTL is never served as a pass, and a fresh instance runs the check instead of
answering (`api/routes/canary.py`). Once the 3 daily runs are spent, the last result is served as is
for one TTL, flagged stale up to 2 x TTL, then `503 {"status":"stale"}` until UTC midnight, so in
this configuration it is **not a continuous monitor**. The monitor must not hit `/readyz` (one real LLM call per hit).
LLM budget against the Groq limits: `docs/ops/canary-budget.md`. The WS-path
`.github/workflows/canary.yml` now runs once a day (3 core queries + 8 card-count checks, paced
65 s apart; floors in `scripts/ops/canary_card_checks.json`). Background numbers:
`reports/w8-inventory-2026-11-03.md` (historical; it describes the removed keep-warm workflow).

### Switch Cloud Run to the dedicated runtime service account

Status: the SA and its bindings are defined in `scripts/ops/setup_deploy_iam.sh`; **nothing below has
been run**. Every command here that writes to production needs GG's explicit approval at run time.

The service (`asa-stylist-api`, revisions `00016-wev` serving and `00013-leh` rollback at the time of
writing) runs as the **default compute service account**
`631709154646-compute@developer.gserviceaccount.com`, which holds project-level `roles/editor`. Any code
execution inside the container therefore has Editor on the project, and the deployer's
`iam.serviceAccountUser` on it is an Editor-reachable grant. The target is
`stylemaitri-runtime@stylemaitri-prod-260813.iam.gserviceaccount.com`, which the script gives only:

| Role | Scope | Why |
|---|---|---|
| `roles/secretmanager.secretAccessor` | each of `asa-database-url`, `asa-demo-jwt-secret`, `asa-groq-api-key`, `asa-supabase-url`, `CANARY_TOKEN` (secret-level) | the service reads exactly these 5, all as env-var secret refs at `:latest` |
| `roles/storage.objectViewer` | bucket `gs://asa-demo-indices-stylemaitri-prod` only | the app only lists and downloads (`src/retrieval/index_store.py`); it never writes to GCS |

No project-level role, no `roles/logging.logWriter` (Cloud Run ships container stdout/stderr to Cloud
Logging by itself, and the app never calls the Logging API), no `roles/editor`, no Cloud SQL, no `run.*`.
The deployer additionally gets `roles/iam.serviceAccountUser` on the new SA (SA-level) so CI can deploy
revisions that run as it.

#### Pre-flight checklist

1. `bash scripts/ops/setup_deploy_iam.sh` has been run for real (step 1 below) and its step 6c printed
   both `OK:` lines (deployer holds exactly writer + tag mover on the repo; runtime SA holds no
   project-level role).
2. `gcloud run services describe asa-stylist-api --region asia-south1 --project stylemaitri-prod-260813 --account=gaurav.gandhi1129@gmail.com --format=json`:
   confirm traffic is pinned by revision name (100% to one named revision, so a new revision is
   unrouted until `update-traffic`), note the serving and rollback revision names, and that
   `autoscaling.knative.dev/minScale` is absent or `0`.
3. No CI deploy is running or about to run (see "Interaction with `deploy.yml`" below).
4. We cannot read the secrets *as the new SA* from here (`gcloud secrets versions access` would run as
   our own identity and prove nothing). The proof that the new SA can read them, download the index and
   reach the database is the tag-URL `/readyz` in step 3: the container fails to start (or `/readyz` is
   503) if any of that is missing.

#### 1. Create the SA and bindings (writes IAM; approval needed)

```bash
DRY_RUN=1 bash scripts/ops/setup_deploy_iam.sh   # review every mutation first
bash scripts/ops/setup_deploy_iam.sh             # idempotent; ends with the 6c verification
```

This does not touch the compute SA, the service, or any revision.

#### 2. Create a no-traffic tagged revision as the new SA (prod write; approval needed)

```bash
NEWSA=stylemaitri-runtime@stylemaitri-prod-260813.iam.gserviceaccount.com
gcloud run services update asa-stylist-api --region=asia-south1 --project=stylemaitri-prod-260813 \
  --account=gaurav.gandhi1129@gmail.com \
  --service-account="$NEWSA" --no-traffic --tag=sa-switch
```

Known traps:

- The service template carries `minScale`/`maxScale`/startup-CPU-boost. `--min-instances` is **not**
  passed here, so check afterwards that the new revision has no `minScale` above 0 (assert below). Do not
  add `--min-instances=1`.
- Traffic is pinned by revision name, so this update is unrouted until step 4. `--no-traffic` plus the
  tag gives a private URL `https://sa-switch---asa-stylist-api-ec3mwppesa-el.a.run.app`.
- The update also becomes the **service template**: later `gcloud run deploy` calls (CI) inherit the new
  SA. That is the point, but it means rollback (step 5) must also be considered against CI (see below).
- If the bucket or a secret is not readable by the new SA, the new revision fails its startup probe and
  the command exits non-zero: no traffic was routed, nothing to undo except the tag.

```bash
REV=$(gcloud run services describe asa-stylist-api --region=asia-south1 --project=stylemaitri-prod-260813 \
  --account=gaurav.gandhi1129@gmail.com --format=json \
  | jq -r '[.status.traffic[] | select(.tag == "sa-switch")][0].revisionName // empty')   # same query deploy.yml uses
test -n "$REV" && echo "$REV"
gcloud run revisions describe "$REV" --region=asia-south1 --project=stylemaitri-prod-260813 \
  --account=gaurav.gandhi1129@gmail.com --format=json > "${TMPDIR:-/tmp}/rev-sa.json"
# assert: serviceAccountName == $NEWSA and minScale absent or "0"
jq -r '.spec.serviceAccountName, (.metadata.annotations["autoscaling.knative.dev/minScale"] // "0")' "${TMPDIR:-/tmp}/rev-sa.json"
rm -f "${TMPDIR:-/tmp}/rev-sa.json"   # temp copy only; do not leave revision JSON in the working directory
```

#### 3. Smoke the tag URL (read-only)

The non-root `app` user (uid 10001) owns `/app/data/processed`, where the index lands. The index
download authenticates through the metadata server for the attached SA (Application Default
Credentials; there are no key files in the image), so a green `/readyz` on the tag URL proves the whole
chain as the new SA and as the non-root user.

```bash
TAG_URL=https://sa-switch---asa-stylist-api-ec3mwppesa-el.a.run.app
curl -sS -w '\n%{http_code}\n' "$TAG_URL/readyz"
curl -sS -w '\n%{http_code}\n' "$TAG_URL/canary/status"
python scripts/ops/deploy_smoke.py --base-url "$TAG_URL" --live-path /api/brand   # liveness, /readyz, /demo/session, 1 REST /chat (2 LLM calls)
```

Required: `/readyz` is HTTP 200 with `"status":"ready"` and `retriever`, `catalogue`, `llm`, `database`
and `schema` all starting with `ok` (retriever and catalogue prove the index was downloaded from the
bucket as the new SA; llm proves `asa-groq-api-key` was readable; database and schema prove
`asa-database-url`). `/canary/status` is a cheap secondary check (the canary reads `CANARY_TOKEN`; it may
answer 503 `stale` on a fresh instance with no result, which is not an SA problem). One WebSocket chat
via the tag URL is optional when the smoke's REST `/chat` is deemed enough. Then read the new revision's logs and expect no `PermissionDenied`/`403`:

```bash
gcloud logging read "resource.type=cloud_run_revision AND resource.labels.revision_name=$REV AND severity>=WARNING" \
  --freshness=15m --limit=50 --project=stylemaitri-prod-260813 --account=gaurav.gandhi1129@gmail.com
```

If anything is not green, stop. Production is unaffected; remove the tag later with
`gcloud run services update-traffic asa-stylist-api --remove-tags=sa-switch ...` (see step 5 for the
template caveat).

#### 4. Shift 100% only if step 3 was fully green (prod write; approval needed)

```bash
gcloud run services update-traffic asa-stylist-api --to-revisions="$REV"=100 \
  --region=asia-south1 --project=stylemaitri-prod-260813 --account=gaurav.gandhi1129@gmail.com
```

Then verify: no `minScale` on the serving revision (the jq line from step 2 against `$REV`),
`curl "$SERVICE_URL/readyz"` on the main URL is 200/`ready`, and logs have no permission errors for a
few minutes of real traffic.

#### 5. Rollback

The previous revision (`00013-leh`, plus whichever revision was serving) runs as the compute SA and
stays startable because **this PR and these steps do not remove anything from the compute SA**: its
per-secret `secretAccessor` bindings and project `roles/editor` stay until the separate step 6. Roll
back at any time by routing 100% to the previous revision *by name*:

```bash
gcloud run services update-traffic asa-stylist-api --to-revisions=<PREVIOUS_REVISION>=100 \
  --region=asia-south1 --project=stylemaitri-prod-260813 --account=gaurav.gandhi1129@gmail.com
```

Caveat: this only moves traffic. The service **template** still names the new SA, so the next CI deploy
creates a revision as the new SA and then fails the parity check against the (compute-SA) serving
revision, fail-closed with no traffic shifted. If you roll back and want CI to work again, also reset
the template: `gcloud run services update asa-stylist-api --service-account=<compute SA> --no-traffic
--region=asia-south1 --project=stylemaitri-prod-260813` (a no-traffic update; do it only after the cause
is understood).

#### 6. Later and separately approved: drop the compute SA's access

Only after (a) a CI deploy has succeeded with the new SA as the serving revision and (b) the rollback
revision that runs as the compute SA has been replaced by newer revisions (so nothing you may roll back to
still depends on the compute SA):

```bash
REMOVE_COMPUTE_ACTAS=1 bash scripts/ops/setup_deploy_iam.sh   # refuses unless the service already runs as the new SA

COMPUTE=631709154646-compute@developer.gserviceaccount.com
for s in asa-database-url asa-demo-jwt-secret asa-groq-api-key asa-supabase-url CANARY_TOKEN; do
  gcloud secrets remove-iam-policy-binding "$s" --member="serviceAccount:$COMPUTE" \
    --role=roles/secretmanager.secretAccessor --project=stylemaitri-prod-260813 --account=gaurav.gandhi1129@gmail.com
done
gcloud projects remove-iam-policy-binding stylemaitri-prod-260813 --member="serviceAccount:$COMPUTE" \
  --role=roles/editor --account=gaurav.gandhi1129@gmail.com
```

Before the last command, check nothing else on the project relies on the compute SA's Editor (Cloud
Build default builds, other services, the old `run-sources-*` deploy path); images are built on the
GitHub runner, but confirm.

#### Interaction with `deploy.yml` (read from the workflow, not assumed)

`deploy.yml` step "Assert new revision kept prod config" builds `cfg-prev.json` from the **serving**
revision and `cfg-new.json` from the new revision with the same jq view, including
`serviceAccount: .spec.serviceAccountName`, and runs `diff -u`; any difference (SA included) fails the
step before any traffic shift. It never names an SA itself and `gcloud run deploy` there passes no
`--service-account`, so the new revision inherits the **service template's** SA.

- After steps 2 and 4 (template = new SA, serving = new SA) the next deploy inherits the new SA, the
  two views match, and parity passes. No `deploy.yml` change is needed for the switch.
- The deployer needs `roles/iam.serviceAccountUser` on the SA the template names, otherwise the deploy
  is rejected for lack of `iam.serviceAccounts.actAs`. The script grants it on the new SA (step 4f) and
  keeps it on the compute SA until `REMOVE_COMPUTE_ACTAS=1`.
- Window to avoid: between step 2 (template flipped) and step 4 (traffic shifted), a CI deploy would
  inherit the new SA while the serving revision still runs as the compute SA, so parity would fail
  closed. Do not merge to `master` (which triggers a deploy) while the switch is in progress.

### Not done by this pipeline

Frontend (Vercel) deploys, Secret Manager changes, index uploads to GCS and DB migrations are
unchanged and remain manual (see the sections above).

## 0.x-minor-is-breaking dependencies on sensitive paths

Under semver a 0.x library may break in any MINOR release, so a Dependabot minor bump is not a
routine update when the library sits on a sensitive path. These are excluded from minor-update
PRs in `.github/dependabot.yml` (patch updates are still proposed):

| Package | Why sensitive | Excluded updates |
|---|---|---|
| `@supabase/ssr` (frontend) | auth path: session cookies for magic-link sign-in; the 0.6.1 -> 0.12.7 jump in PR #90 is the motivating case | minor |

To update one deliberately: bump it by hand on a branch, let Vercel build a preview, and complete
a real magic-link sign-in on that preview (request the link, follow it, confirm a signed-in
session, reload and confirm it persists, sign out) before merging. Add new entries here and to
the Dependabot ignore list together.
