# Integration log: catalogue refresh (V3c stack + incremental builder)

Branch `feat/catalogue-refresh`, from `origin/master` 5ed8bfc. Two lines of work were written
without seeing each other and overlap in the fetch, the build, the orchestration, the state format
and the alert handling. This file records, per overlap, what was kept, what was dropped or adapted,
and why. Principle (architect): the builder owns **fetch and build** (tested, paced, fail-closed);
V3c owns **publish, retention, preflight, rollout and the prod-alert lifecycle**. No fail-closed
check was weakened; no second path was kept next to the first.

## What came in

| Source | How | Result |
|---|---|---|
| V3c #112 (feat/v3c-refresh-rollout) | cherry-picked, then dropped as a no-op | commit message says so; see O1 |
| V3c #113 build store, #114 orchestrator, #115 workflow + alert, #116 retention, #117/#118 gates and checks, #119 deploy rollout mode, #120 runbook | one cherry-pick each, in order, one commit per PR | #119 needed a hand merge into deploy.yml (O6) |
| `origin/feat/index-refresh-rollout` bb514c8 (34 commits) | `git merge` | clean; its parts already in master via #144 were identical ancestors |

Excluded from the builder merge: the 15 files under `reports/6e-dry-run/` (run D/E/F outputs; the
path is gitignored and force-added there). `grep` found only two references, both in prose/example
output paths (`docs/ops/incremental-build-rules.md` line 199, the usage line of
`scripts/ops/compare_served_vs_state.py`); no code or test reads them.

## Overlap decisions

| # | Overlap | Kept | Dropped / adapted | Why |
|---|---|---|---|---|
| O1 | Two polite fetchers: V3c `refresh_feed.py` (#112) and the builder's `delta_fetch.py` (built on `refresh_feed`) | master's `refresh_feed.py` (#142, later revision: 100k item cap, bounded 5xx backoff, Retry-After <= 60 s, thread-safe limiter) as the low-level library, the builder's `delta_fetch.py` as the fetch step | V3c #112's older copy of `refresh_feed.py` and `test_refresh_feed.py` dropped (add/add conflict, master's is a strict superset). The builder merge then adds its own small edits to `refresh_feed.py` | `delta_fetch` imports `refresh_feed`, so there is one fetcher stack; 60 requests/store, 2.0 s gap, 40/3.0 s overrides for the 13 stores, resumable, sitemap evidence for the drop rule |
| O2 | Two orchestrators: V3c `refresh_index.py` (fetch -> `--build-cmd` -> manifest -> validate -> publish) vs the builder's fetch -> build | the builder's fetch and build; V3c's gates and publish | `refresh_index.py` lost its own fetch stage (`write_raw_csvs`, fixture fetcher, `check_fetch_health` on `FetchResult`), its `--build-cmd` / `CommandBuilder` / `BuildContext` seam and `--stores`/`--feed-fixtures`; it now takes `--built-dir` and `--fetch-summary` (delta_fetch `fetch.json`). Tests rewritten (22 pass) | The seam existed only because there was no builder ("Not built" in the #120 runbook); the builder fills it. The fetch gate is the same rule (>= 50 % of refreshable stores `ok` or `partial`) on the builder's statuses, and fails closed on a missing `stores` list |
| O3 | Builder output is a state file (`index-state.npz`), the loader and manifest need the served layout | new `scripts/ops/state_to_build_dir.py` | none | The gap between the two lines: writes dense/clip FAISS, BM25 and `catalogue.parquet` from the state's own vectors, no re-embedding; round-trip tested against `seed_state_from_served` |
| O4 | State format and previous state: builder `index-state.npz` (+ `fetch-state.json.gz`) vs V3c "previous build = newest manifest" | both, with different jobs: the manifest of the newest build is the previous build for the gates; the state is the previous state for the builder | new `seed_from_bucket.py` builds the first previous state from the served build (sha256 and size verified against the manifest, read-only store). Later runs may continue from a prior run's artifacts (`prev_run_id`) | rules section 8: the rollout base IS the served catalogue; the first run's "previous known" is the seeded served count |
| O5 | Two workflows: V3c `refresh-index.yml` and the builder's `incremental-build-dry-run.yml` (+ its inert publish stub) | one new `catalogue-refresh.yml` (git-moved from `refresh-index.yml`) with the dry-run workflow's inputs, ONNX restore, embedder parity test, resumable artifacts and dead-link sample | `incremental-build-dry-run.yml` deleted (its job is `publish=false`); `refresh-index.yml`'s schedule, `REFRESH_ENABLED`, `REFRESH_BUILD_CMD` removed (schedule is a later PR) | One path. `export-onnx-cache.yml` stays and its comments now point at the new workflow |
| O6 | deploy.yml: V3c #119 (rollout mode, `INDEX_BUILD_ID` pin, `check_parity.py`) vs master #152 (`DISABLE_API_DOCS=true`, `api_docs_switch.py parity`) | both behaviours in one step | gcloud gets a single `--update-env-vars` (a repeated flag keeps only the last) carrying `DISABLE_API_DOCS=true` always and `INDEX_BUILD_ID` in rollout mode. `check_parity.py` now excludes both names from the env diff, asserts the docs flag is the literal `true` exactly once, and keeps the pin assertions. `api_docs_switch.py` lost its `parity` subcommand (kept `routes`); its parity tests moved to `test_check_parity.py` | Two parity scripts could not both run (one rejects the pin, the other the flag). Strictness is unchanged: any other env, limits, concurrency, timeout, SA or maxScale difference still fails before traffic moves |
| O7 | Alert handling: V3c `refresh_alert.py` (job-failure issue) vs the builder's `sitemap_alert.py` (refused-drop table, had a TODO) | both, one lifecycle | `refresh_alert.py` gained `title`/`body` and `--issue-json`: it accepts only the title `sitemap_alert.TITLE`, redacts the body, and opens, comments or closes exactly that one issue. TODO(owner) in `sitemap_alert.py` and the one in rules section 8 resolved | The refused-drop issue is its own stable-titled `prod-alert`, independent of the job-failure issue; closes on the first publish run with no refused drop. Only `publish=true` runs alert; a dry run shows the table in the step summary |
| O8 | Large-drop rule thresholds | builder's (section 8, pre-registered 2026-12-16): complete sitemap AND listed >= 0.8 x previous known | V3c has no equivalent (its per-store gate is the 50 % drop in `validate_store_counts`, kept as a second, independent gate on the result) | not tuned in this PR |

## Gates, in the order a publish run meets them

1. `Validate inputs` (build job): `publish=true` only on `refs/heads/master`, `embedder=real`, no `stores` subset.
2. Fetch (builder): per-store budgets, robots, 429/challenge stops; a stopped store is carried over.
3. Builder: sitemap large-drop rule per store; embedder parity test (cosine >= 0.9999) before the build.
4. Orchestrator (publish job): fetch gate (>= 50 % refreshable stores fresh), build id strictly newer than the previous build, manifest verifier (files, hashes, registry stores, +-30 % total), per-store drop (> 50 % for stores with >= 20 items, or a vanished store), create-only upload with the manifest last.
5. Preflight: the previous revision's pinned build still exists.
6. Rollout (`deploy.yml`, index mode): tag smoke incl. `/readyz` build assertions, parity, docs routes, shift, post-shift check, automatic rollback.
7. Retention only after a successful rollout.

## Review fixes (verifier findings on 2607d1c)

- H1: the two CI mypy ratchet errors are fixed in code (no ignores); `mypy-baseline.txt` is untouched because `scripts/mypy_ratchet.py --update` rewrites it from the local mypy run, which is environment dependent (local run: 84 "no longer occur" against CI's 52).
- M1: every state row carries `real|fake|seed` (reused vectors keep the marker of their source row; the header carries the model ids). With `publish=true` the builder and the exporter run `--require-publishable`: a fake embedder, a fake row, or an unmarked row on a non-seed state (seed rows are recognised by the `served-seed` hash) is refused with the reason named. The publish run also refuses a `prev_run_id` that is not a "Catalogue refresh" run on master. Offline limit: the embedder of that earlier run cannot be queried, so the marker inside the downloaded state is the check that carries the weight. States written before the marker read as `unknown` and are therefore refused for publishing unless they are seeds.
- M2 (decided): **no automated revision deletion.** The revision-pruning step and its `prune_revisions` input are removed; master never deleted revisions and neither does this branch. Instead the `revision-count` job in `deploy.yml` (after every successful code deploy and index rollout) lists revisions read-only and opens/updates one `prod-alert` issue when the service has more than 500 (Cloud Run's cap is 1000; threshold in `scripts/ops/revision_alert.py`, closed again when the count falls). An unreadable or empty listing fails that job visibly (never "0 revisions") and never rolls back or blocks the deploy; in a rollout its failure is shown but not propagated as a failed rollout. Deleting old revisions is a manual GG step. Needs `run.revisions.list` on the deployer (`roles/run.developer` on the service, UNVERIFIED); no role was added.
- L3: the rollout job passes `GCP_DEPLOY_WIF_PROVIDER` and `GCP_DEPLOY_SERVICE_ACCOUNT` only; `secrets: inherit` is gone.
- Decision (a), article_id uniqueness: the serving loaders key on `article_id` alone (`src/retrieval/hybrid_search.py:407` `catalogue_df.set_index("article_id")`, `src/retrieval/sparse_search.py:164` and `:181` `_id_to_pos = {aid: i ...}`), not on (store, article_id). `state_to_build_dir.py` therefore refuses an `article_id` shared by two stores (test `test_the_same_article_id_in_two_stores_is_refused`). Whether the real feeds can collide is NOT MEASURED here (no feed was fetched); the refusal makes a collision loud instead of a silent shadow.
- Skipped-ancestor bug (found by the real dry run 49912305830): `publish`, `preflight`, `rollout` and `retain` had no status function in their `if:`, so GitHub's implicit `success()` skipped them whenever `seed` was skipped (every branch run, and every master run with `prev_run_id`) while the run stayed green. Each now starts with `!cancelled()` and keeps every explicit gate; `build` already tolerated a skipped seed. The alert job additionally fails the run when the build succeeded but `publish` did not (publish runs only, see (b)). Tests: `tests/test_refresh_workflow_status_functions.py`.
- Decision (b): the large-drop and refresh alerts stay on publish runs only (the alert job); no change.

## Not resolved here (needs a human)

- The publisher identity `stylemaitri-index-publisher` and its WIF binding do not exist (GG creates them); the workflow fails clearly without it and uses no other identity.
- A branch run cannot read the bucket (WIF is repo + master), so a branch dry run validates against an empty store: count gates skipped. The first real gated numbers come from a master run.
- Nothing in this branch has run on a real runner, against the cloud or a real feed. Verified locally: the Python tests, YAML structure tests and actionlint where available (see the PR body).
