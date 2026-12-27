# Security notes: GitHub-to-GCP identities

Recorded 2026-12-20. These are facts read from the live project (read-only `gcloud`, run as the owner
account), not a change. Update this file whenever a pool, provider or binding changes.

## Workload Identity Federation pools

| pool / provider | attribute condition | used by |
|---|---|---|
| `github-deploy-pool` / `github-deploy-provider` | `assertion.repository=='gaurav-gandhi-2411/agentic-shopping-assistant' && assertion.ref=='refs/heads/master'` | deployer and index publisher (deploy.yml, catalogue-refresh.yml) |
| `github-pool` / `github-provider` | `assertion.repository_owner=='gaurav-gandhi-2411'` | read-only CI index reader (ci.yml, and the deploy.yml `index-preflight` job) |

## The read-only reader's provider accepts every repo of the owner

- **What the condition allows:** the `github-pool` provider accepts an OIDC token from ANY repository owned by
  `gaurav-gandhi-2411`, on any branch or event. It is not pinned to this repo.
- **What protects the reader:** the binding on the service account. `stylemaitri-ci-index-reader` grants
  `roles/iam.workloadIdentityUser` only to
  `principalSet://.../github-pool/attribute.repository/gaurav-gandhi-2411/agentic-shopping-assistant`. A token
  from another repo passes the provider but cannot impersonate this service account.
- **What the reader can do:** it holds `roles/storage.objectViewer` on `gs://asa-demo-indices-stylemaitri-prod`
  only, and no write, delete or Cloud Run rights.
- **The binding is repo-wide, not ref-pinned:** any branch of this repo (including a PR branch) can mint the
  reader token. Low risk: the reader is read-only and limited to one bucket.
- **Do NOT change the `github-pool` provider.** It may be shared with other repos of the same owner, and
  narrowing its condition could break their CI. Any tightening goes on the service-account binding instead.
- **Rule for new bindings:** any new service account bound through `github-pool` must also be bound to a
  single-repo `principalSet`, never to the whole pool.

## Write-capable identities are master-pinned

- **Deployer and publisher:** `stylemaitri-deployer` and `stylemaitri-index-publisher` are reachable only
  through `github-deploy-pool`. Its provider condition requires this repo AND `refs/heads/master`.
- **The publisher's role:** the publisher's custom role `indexPublisher` is
  `storage.objects.{create,get,list,update}` on the index bucket, with no delete.
- **What actually deletes builds:** only the bucket lifecycle rule (`daysSinceCustomTime >= 1` under
  `builds/`). Soft delete is OFF (zero-cost rule).
- **The protection:** retention never marks a build referenced by any existing revision, and it re-checks
  before each write. The `index-preflight` job refuses to deploy a marked build. These two rules plus the
  1-day delay are the protection (see DEPLOY.md and first-gated-rollout.md section 4). They do not
  cover a build marked between the preflight and the new revision: the later rescue is best-effort
  there (DEPLOY.md, operating note b).
- **Owner impersonation:** the owner account cannot impersonate these service accounts from a workstation
  (`iam.serviceAccounts.getAccessToken` is denied). That is intended: their writes happen only from master
  CI.
