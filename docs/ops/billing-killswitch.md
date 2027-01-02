# Billing kill-switch for stylemaitri-prod-260813

**Status: code and tests only. Nothing is created or deployed. Every command below is for GG, after the project is linked
to the new billing account, in the order of ops/recovery-sequence-relink.md (local, not in the repository).**

Budgets alone never stop spending: they only send e-mails and messages. This kill-switch turns the budget's message into
an action. When the **actual** cost of the current month reaches the limit (default $5, GG may change it), it removes
the billing account from this one project.

```
Cloud Billing budget (scoped to this project, $5)
   └─ Pub/Sub topic billing-killswitch  (budget sends its state several times a day)
        └─ Cloud Run function billing-killswitch (deploy/billing-killswitch/main.py)
             └─ cloudbilling projects.updateBillingInfo {billingAccountName: ""}  → billing detached
```

Facts marked **(unconfirmed)** come from memory of Google's documentation. The billing documentation pages
(docs.cloud.google.com) could not be read in the session that wrote this (2027-01-02, fetch denied). Check each one
on the page named before relying on it. Facts without the mark were read on cloud.google.com/run/pricing and
cloud.google.com/pubsub/pricing that day.

## What detaching billing does, and how to undo it

- **Effect**: the project has no billing account. Expected to look like 2026-12-31 to 2027-01-01 **(unconfirmed: then the
  linked account was closed, not detached)**. Cloud Run stops serving. `/ping` gave 500
  "billing is disabled for this project" then. Secret Manager, Scheduler and Artifact Registry answer BILLING_DISABLED.
  The Vercel frontend stays up but cannot reach the API. The uptime alert (#211 style) opens an issue.
- **Data**: nothing is deleted at once. After 2026-12-31 the service, 41 revisions, buckets, service accounts and WIF
  providers were all still there a day later. Google may delete resources of a project that stays without billing
  for a long time **(unconfirmed: the period and the kinds of resources are on "Disable billing for a project",
  cloud.google.com/billing/docs/how-to/modify-project)**. Treat a detach as "relink within days", not weeks.
- **It overshoots**: budget cost data lags actual usage, by hours up to about a day **(unconfirmed)**. The bill can
  end above $5. The kill-switch bounds a runaway; it is not an exact cap.
- **Restore**, in this order. Steps 1 and 2 matter: in the same month the next budget message would detach again at once.
  1. Disconnect the kill-switch from the budget: Console > Billing (new account) > Budgets & alerts > the budget > Edit >
     untick "Connect a Pub/Sub topic to this budget" > Save. This is a setting of the billing account, so it should work while
     the project has no billing **(unconfirmed)**. Without a message the function does nothing.
  2. Find and fix the cause of the cost (Billing > Reports, group by SKU). Raising LIMIT is GG's decision only.
  3. Relink: Console > Billing > Account management (of the project) > Change billing > choose the new account > Set account.
  4. Check `/ping` and `/readyz` (both 200). No redeploy should be needed **(unconfirmed)**. At once, before anything else,
     set the function to dry run, so that a message still queued or redelivered from before step 1 cannot detach again:
     `gcloud run services update billing-killswitch --region=asia-south1 --update-env-vars=DRY_RUN=true --account=gaurav.gandhi1129@gmail.com --project=stylemaitri-prod-260813`
  5. If the month's cost is still at or above LIMIT, leave the topic disconnected until the 1st of next month (Pacific
     time), or raise LIMIT (GG). Otherwise connect the topic again (setup step 7), then set `DRY_RUN=false` (command of setup step 9).

## What it needs (least privilege)

| Who | Role | On | Why |
|---|---|---|---|
| `billing-killswitch@stylemaitri-prod-260813.iam.gserviceaccount.com` (new, only this job) | `roles/billing.projectManager` (Project Billing Manager) | the project only | read `billingInfo`, remove the billing account **(unconfirmed that no role on the billing account is needed to UNLINK; linking needs one, unlinking is a project permission, `resourcemanager.projects.deleteBillingAssignment`)** |
| the same account | none else | | no Storage, no Run admin, no Secret Manager |
| Pub/Sub trigger identity | `roles/run.invoker` on the function | the function | Eventarc pushes the message **(unconfirmed: `gcloud functions deploy --trigger-topic` sets this up, with the trigger service account below)** |
| gaurav.gandhi1129@gmail.com | Billing Account Administrator (or Costs Manager) on the NEW billing account | billing account | create the budget and connect it to the topic |

Sole-identity mandate: every command runs with `--account=gaurav.gandhi1129@gmail.com`. No binding for any other
Google account is added anywhere.

## Its own monthly cost

| Item | Use per month (worst case) | Free per month | Cost |
|---|---|---|---|
| Budget notifications → Pub/Sub | ~2,232 messages (assumed one per 20 min; Google says "several times a day" **(unconfirmed)**), billed at 1 KB minimum per request → ~2.2 MB | 10 GiB of message delivery per billing account | $0 |
| Function invocations (Cloud Run request-based) | 2,232 requests × ≤1 s × 0.167 vCPU, 256 MiB → ≤373 vCPU-s, ≤558 GiB-s | 180,000 vCPU-s, 360,000 GiB-s, 2 M requests, **shared with asa-stylist-api** (free tier is per billing account) | $0 while the service stays in the free tier too |
| Region | asia-south1 is Tier 1 pricing (read on the Run pricing page) | | |
| Cloud Build, one deploy | ~1-2 build minutes | 2,500 build-minutes **(unconfirmed)** | $0 |
| Artifact Registry, the function's image (`gcf-artifacts`, about 0.1-0.3 GB **(unconfirmed size)**) | stored all month | 0.5 GB per billing account **(unconfirmed)**, already used up by the service images (about 1.5-2.3 GB) | **about $0.01-0.03 a month** at $0.10/GB **(unconfirmed price)** |
| Eventarc Pub/Sub trigger | | no charge beyond Pub/Sub **(unconfirmed)** | $0 |

So it does not fit the free tier completely: the image storage costs cents, because the service images already fill
the free storage. To keep that minimal, the image repository gets a keep-one policy (step 6). The Run pricing page
warns: "if you exceed the Artifact Registry free tier, you will incur charges for deploying your functions".

## Setup (GG, after relinking; about 10 minutes; expected cost of the setup itself $0)

Run every command in **Git Bash**, not PowerShell: PowerShell treats `\"` and unquoted comma lists differently, so the
`--message` JSON and the `--set-env-vars` list would reach gcloud changed. Shell variables are NOT used here on purpose:
paste the real values. `<NEW_ACCOUNT>` is the new billing account id
(`XXXXXX-XXXXXX-XXXXXX`), `<CUR>` its currency (USD or INR, shown on the billing account's overview).

1. Budget first (console steps: docs/ops/billing-killswitch.md, "Budget alerts" below). Its id is needed in step 5.
2. Enable the APIs (free; answer the prompts yourself):
   `gcloud services enable pubsub.googleapis.com eventarc.googleapis.com cloudfunctions.googleapis.com cloudbuild.googleapis.com run.googleapis.com artifactregistry.googleapis.com cloudbilling.googleapis.com --account=gaurav.gandhi1129@gmail.com --project=stylemaitri-prod-260813`
3. Topic: `gcloud pubsub topics create billing-killswitch --account=gaurav.gandhi1129@gmail.com --project=stylemaitri-prod-260813`
4. Identity and its one role:
   `gcloud iam service-accounts create billing-killswitch --display-name="Billing kill-switch (detach only)" --account=gaurav.gandhi1129@gmail.com --project=stylemaitri-prod-260813`
   `gcloud projects add-iam-policy-binding stylemaitri-prod-260813 --member=serviceAccount:billing-killswitch@stylemaitri-prod-260813.iam.gserviceaccount.com --role=roles/billing.projectManager --condition=None --account=gaurav.gandhi1129@gmail.com`
5. Deploy in DRY RUN from a checkout of THIS PR's branch, `feat/billing-killswitch`, at the repository root. This comes
   before any merge: merges wait until CI has run once after relinking. Check `git log -1` shows the reviewed head first.
   `gcloud functions deploy billing-killswitch --gen2 --region=asia-south1 --runtime=python312 --source=deploy/billing-killswitch --entry-point=on_budget --trigger-topic=billing-killswitch --service-account=billing-killswitch@stylemaitri-prod-260813.iam.gserviceaccount.com --trigger-service-account=billing-killswitch@stylemaitri-prod-260813.iam.gserviceaccount.com --memory=256Mi --max-instances=1 --no-allow-unauthenticated --set-env-vars=PROJECT_ID=stylemaitri-prod-260813,LIMIT=5,CURRENCY=<CUR>,BILLING_ACCOUNT_ID=<NEW_ACCOUNT>,BUDGET_ID=unknown,DRY_RUN=true --account=gaurav.gandhi1129@gmail.com --project=stylemaitri-prod-260813`
   If `<CUR>` is INR, LIMIT is in rupees (e.g. 430 for about $5): GG's number.
   The trigger identity then also needs `roles/run.invoker` on the function **(unconfirmed whether deploy adds it)**:
   `gcloud run services add-iam-policy-binding billing-killswitch --region=asia-south1 --member=serviceAccount:billing-killswitch@stylemaitri-prod-260813.iam.gserviceaccount.com --role=roles/run.invoker --account=gaurav.gandhi1129@gmail.com --project=stylemaitri-prod-260813`
6. Keep only the newest function image (limits the storage above). First, on its own, list what is in the repository;
   STOP if it fails, prints nothing, or shows anything that is not the kill-switch:
   `gcloud artifacts docker images list asia-south1-docker.pkg.dev/stylemaitri-prod-260813/gcf-artifacts --include-tags --project=stylemaitri-prod-260813 --account=gaurav.gandhi1129@gmail.com`
   Then Console > Artifact Registry > `gcf-artifacts` (asia-south1) > Edit > Cleanup policies, TWO policies: a **Delete**
   policy (tag state: any; older than 1 day) and a **Keep** policy (keep most recent versions: 1). A keep policy alone
   deletes nothing; it only protects **(unconfirmed from memory: check the cleanup-policy page)**. This is the same shape
   as scripts/ops/ar_cleanup_policy.json for the service images. Turn the cleanup policy's own dry run off only after
   checking its preview.
   **IRREVERSIBLE:** once the policy runs, every older image in `gcf-artifacts` is deleted for good, and a deleted
   image cannot be rolled back to. Only the kill-switch's images should live in this repository. Check in the
   preview that nothing else is listed before the dry run is turned off.
7. Connect the budget to the topic: Console > Billing (new account) > Budgets & alerts > the budget > Edit >
   "Manage notifications" > tick "Connect a Pub/Sub topic to this budget" > project stylemaitri-prod-260813 > topic billing-killswitch > Save. The console lets the billing service publish to the topic **(unconfirmed; if the messages never arrive, check the topic's IAM for a billing publisher)**.
8. Read the real budget id: within a few hours a message arrives, is refused (BUDGET_ID=unknown), and its log line shows it:
   `gcloud logging read "resource.labels.service_name=billing-killswitch AND jsonPayload.outcome=refused" --limit=1 --format="value(jsonPayload.budget_id)" --account=gaurav.gandhi1129@gmail.com --project=stylemaitri-prod-260813`
   Set it: `gcloud run services update billing-killswitch --region=asia-south1 --update-env-vars=BUDGET_ID=<ID> --account=gaurav.gandhi1129@gmail.com --project=stylemaitri-prod-260813`
9. Safe test, still in dry run (below). Then the **mandatory permission test** (below): without it the first real
   detach could fail on permissions at the moment it is needed. Only after both pass, GG's decision:
   `gcloud run services update billing-killswitch --region=asia-south1 --update-env-vars=DRY_RUN=false --project=stylemaitri-prod-260813 --account=gaurav.gandhi1129@gmail.com`
   Read back: `gcloud run services describe billing-killswitch --region=asia-south1 --format="yaml(spec.template.spec.containers[0].env)" --project=stylemaitri-prod-260813 --account=gaurav.gandhi1129@gmail.com` must show `DRY_RUN` = `false`.

## Testing it safely

- **Offline** (done in this PR): `pytest tests/test_billing_killswitch.py`, 68 tests. They cover dry run as the default, NaN, Infinity and negative costs,
  a refused setting, foreign account or budget, another currency, forecasts, a late message of an earlier month (Pacific
  time), a detach that did not take effect, and the exact API calls.
- **Dry run in the cloud** (after step 8): publish a crafted message above the limit. Nothing is detached, because
  DRY_RUN=true:
  `gcloud pubsub topics publish billing-killswitch --attribute=billingAccountId=<NEW_ACCOUNT>,budgetId=<ID>,schemaVersion=1.0 --message="{\"costAmount\": 99, \"budgetAmount\": 5, \"currencyCode\": \"<CUR>\", \"costIntervalStart\": \"<first day of this month>T08:00:00Z\"}" --account=gaurav.gandhi1129@gmail.com --project=stylemaitri-prod-260813`
  (in summer: T07:00:00Z). Expect one log line with `"outcome": "would-detach"`, severity WARNING. Then publish one with
  `costAmount` 0.5: `"outcome": "ignored"`.
- **Permission test (mandatory before DRY_RUN=false).** The real detach is not tested on prod: it takes the site down.
  Prove instead that the function's identity may detach, in one of two ways:
  (a) Console > IAM & Admin > Policy Troubleshooter: principal
  `billing-killswitch@stylemaitri-prod-260813.iam.gserviceaccount.com`, resource the project, permission
  `resourcemanager.projects.deleteBillingAssignment` **(unconfirmed permission name: confirm it in the
  roles/billing.projectManager role's list)**. It must show "granted". This is read only and $0.
  (b) A throwaway project linked to the same billing account, created AS gaurav.gandhi1129@gmail.com, with its own
  function copy and topic, and a crafted message with DRY_RUN=false there. Then delete the project after the usual
  checks. Cost $0, about 15 minutes.
  If neither passes, DRY_RUN stays true and the budget alerts are the only guard.
- **Who can trigger it**: anyone who may publish to the topic. Today that should be only the project Owner **(unconfirmed: check the topic's IAM after setup)**. Do not grant
  `pubsub.publisher` on it to anyone.

## Budget alerts at $1, $3 and $5 (console, GG)

One budget carries all three thresholds and the kill-switch topic. Amounts are in the billing account's currency.
With INR, use about ₹86, ₹258 and ₹430 of a ₹430 budget: GG's numbers.

1. Sign in as gaurav.gandhi1129@gmail.com. Console > Billing > choose the NEW billing account.
2. Budgets & alerts > Create budget.
3. Scope: Name `stylemaitri-prod-5usd`. Time range: Monthly. Projects: only `stylemaitri-prod-260813`. Services: all.
   Leave "Discounts" and "Promotions and others" ticked, so that credits lower the measured cost. Next.
4. Amount: Budget type "Specified amount", Target amount 5. Next.
5. Actions: threshold rules, each "Actual" (not "Forecasted"): 20% (= $1), 60% (= $3), 100% (= $5). Optional fourth:
   100% Forecasted, as an early warning only (the kill-switch ignores forecasts).
6. Notifications: tick "Email alerts to billing admins and users". Optionally link monitoring e-mail channels.
7. Tick "Connect a Pub/Sub topic to this budget" only once the topic exists (setup step 7). Finish.

Budgets send e-mail at each threshold once per month **(unconfirmed)** and do not stop anything by themselves.
