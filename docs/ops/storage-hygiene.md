# Image and storage hygiene: prepared, not run

Prepared on 2026-12-31 while Google billing was closed. **Nothing below has been run.** GG runs it, after billing is back
and only if GG decides so. Figures are estimates from list prices. Every command names the owner account and the project in
full (sole-identity rule): paste them as they are, never shortened. Run the commands from a checkout that contains this file,
otherwise the old policy is applied.

**Cannot be undone:** deleting images (section 1), revisions (section 2), the lifecycle rule (section 3: it deletes every
object of that bucket older than a day, now and from then on), secret versions and whole secrets (section 4).

## 1. Container images

**What was reported as 19.5 GB was a misreading.** That number averaged the registry's size readings, which jump while
images are pushed and deleted (up to 47.9 GB for minutes). Between the jumps the readings settle at 2.3 GB, and at
about 2.8 to 5.4 GB on days with several deploys. The cleanup policy is live (audit log: dry run off), and the
falling size says that it deletes.

**Why more than two images remain:** the policy deleted only images older than 1 day, so every image of a busy day
stayed until the next day (31 deploys in December, about 0.76 GB each). It also kept the newest two *and* the tags `live` and
`prev`; after failed deploys those are up to four different images. The resting 2.3 GB equals three images, one more than
expected. Which one it is cannot be seen while billing is closed; the first command shows it.

**Corrected policy** (`scripts/ops/ar_cleanup_policy.json`): the same two keep rules, but everything else goes after 1 hour
instead of 1 day. Expected: two images, about 1.5 GB, about $0.09 a month above the free 0.5 GiB; three or four for a while after
failed deploys. Keeping only the newest one would save about 7 cents and was rejected: after an index-only rollout `live` and
`prev` are the same image, and the previous code image would then be deleted.

```bash
# 1. what is there now; live and prev must both be listed, and prev-preclosure if step 4b of the relink sequence tagged it
gcloud artifacts docker images list asia-south1-docker.pkg.dev/stylemaitri-prod-260813/cloud-run-source-deploy --include-tags --sort-by=~CREATE_TIME --project=stylemaitri-prod-260813 --account=gaurav.gandhi1129@gmail.com
# 2. which revision serves now
gcloud run services describe asa-stylist-api --region=asia-south1 --project=stylemaitri-prod-260813 --format="value(status.traffic)" --account=gaurav.gandhi1129@gmail.com
# 3. its image digest: must equal the image tagged live
gcloud run revisions describe SERVING_REVISION --region=asia-south1 --project=stylemaitri-prod-260813 --format="value(status.imageDigest)" --account=gaurav.gandhi1129@gmail.com
# 4. the digest of the revision to roll back to ("previous (rollback target)" in the summary of the last run that shifted traffic, see section 2): must equal the image tagged prev
gcloud run revisions describe ROLLBACK_REVISION --region=asia-south1 --project=stylemaitri-prod-260813 --format="value(status.imageDigest)" --account=gaurav.gandhi1129@gmail.com
```

**Stop here and compare.** Go on only when both digests match their tags. If one does not, or a command fails or prints nothing, change nothing.
Then run this on its own. It asks no question and **deletes images for good**:

```bash
gcloud artifacts repositories set-cleanup-policies cloud-run-source-deploy --location=asia-south1 --project=stylemaitri-prod-260813 --policy=scripts/ops/ar_cleanup_policy.json --no-dry-run --account=gaurav.gandhi1129@gmail.com
```

A day later run command 1 again; normally two images are left, three while the tag `prev-preclosure` exists (it must still
be listed; the policy keeps every tag that starts with "prev").

There is no rehearsal step on purpose: the keep rules are the ones already live, and a dry run would switch the live policy off.

If command 1 shows an image that is neither tagged nor one of the two newest, or a second package, the policy did not cause it:
the newest-two rule may count per package. Delete it by digest only after comparing it with `live` and `prev`.

## 2. Cloud Run revisions

**Not decided by GG** (2027-01-01: only parts 1 and 3, at the billing relink). Do not run this part without his explicit go.

41 revisions exist. A revision that serves nothing costs nothing; the limit is tidiness, and it removes rollback targets
that no longer work: most pin an image the registry has already deleted.

Keep the serving revision, the one to roll back to, every tagged one and the five newest besides those. No workflow deletes a revision (decision in DEPLOY.md),
so a script prints the commands and GG runs them. **A deleted revision cannot be restored.** `--rollback` names the revision that
served before the current one: "previous (rollback target)" in the summary of the last run that shifted traffic: a Deploy run, or a
Catalogue refresh run that rolled out an index. Put it in place of ROLLBACK_REVISION. An existing but wrong name is not noticed.

The two listings go to a folder outside the checkout (they hold the service's settings; they must never be committed).
Delete the folder when done.

```bash
mkdir -p "$HOME/asa-prune"
gcloud run services describe asa-stylist-api --region=asia-south1 --project=stylemaitri-prod-260813 --format=json --account=gaurav.gandhi1129@gmail.com > "$HOME/asa-prune/service.json"
gcloud run revisions list --service=asa-stylist-api --region=asia-south1 --project=stylemaitri-prod-260813 --format=json --account=gaurav.gandhi1129@gmail.com > "$HOME/asa-prune/revs.json"
python scripts/ops/prune_revisions.py --service-json "$HOME/asa-prune/service.json" --revisions-json "$HOME/asa-prune/revs.json" --rollback ROLLBACK_REVISION --keep 5 --region asia-south1 --project stylemaitri-prod-260813 --account gaurav.gandhi1129@gmail.com
```

Read the printed list before running any of it: neither the serving revision nor the one to roll back to may be in it.
Each printed delete asks for confirmation (no `--quiet`, on purpose). Paste ONE line at a time: pasted together, the next
lines would answer the prompt. Enter alone counts as yes **(unconfirmed default)**; type `n` to refuse.

Revisions and the image each one pins (first 12 characters of the digest), newest first, read on 2026-12-31 (read them again before use):

| Revision | Created | Image | Revision | Created | Image |
|---|---|---|---|---|---|
| 00173-pac | 2026-12-30 | `0317a080f461` | 00110-pef | 2026-12-06 | `ee1105d223e8` |
| 00170-nod | 2026-12-30 | `0b2268e8a05a` | 00107-mer | 2026-12-06 | `b5045b0b413b` |
| 00167-her | 2026-12-29 | `92284fe56688` | 00104-gin | 2026-12-05 | `fcb152f22882` |
| 00164-qif | 2026-12-29 | `a4f55cd56e3b` | 00101-lek | 2026-12-05 | `0e31300a466b` |
| 00161-ziq | 2026-12-29 | `c8fa1b2d5f50` | 00098-cot | 2026-12-05 | `ce947a287c25` |
| 00158-lup | 2026-12-29 | `38f94bc22eaf` | 00095-gap | 2026-12-05 | `a0cd669a5cb6` |
| 00155-gub | 2026-12-29 | `5efa4dd47bca` | 00072-mub | 2026-12-04 | `c77c9e75ab4d` |
| 00152-loz | 2026-12-29 | `e445cc5f8940` | 00069-sen | 2026-12-04 | `5994cdebf05b` |
| 00149-neb | 2026-12-28 | `cdd4e44f7888` | 00066-wiw | 2026-12-01 | `714d90e33e03` |
| 00146-ney | 2026-12-27 | `a19739bf4f0c` | 00063-jup | 2026-12-01 | `57ebc29a85ca` |
| 00143-loj | 2026-12-27 | `929d88abf4ab` | 00060-gif | 2026-11-30 | `d780c8410f41` |
| 00140-bif | 2026-12-27 | `678c59be6b86` | 00057-vox | 2026-11-26 | `0c2931ce448b` |
| 00137-cid | 2026-12-26 | `dfddfde7b963` | wuclean-1942 | 2026-11-21 | `419e84fecd62` |
| 00134-zum | 2026-12-20 | `250a5e6946b9` | 00040-vak | 2026-11-21 | `419e84fecd62` |
| 00131-tul | 2026-12-20 | `18a23bd998ae` | 00037-fam | 2026-11-19 | `bd42e4d2db46` |
| 00128-qeq | 2026-12-20 | `33959f96ab61` | 00034-vew | 2026-11-16 | `c0d62e0ec96f` |
| 00125-rid | 2026-12-18 | `a23d9c2788eb` | 00032-jik | 2026-11-16 | `49b96493dbb1` |
| 00122-qil | 2026-12-17 | `9330d2e2a8b6` | 00029-rat | 2026-11-15 | `49b96493dbb1` |
| 00119-wuy | 2026-12-17 | `3d0f46981f39` | 00026-rab | 2026-11-15 | `5c3520270d77` |
| 00116-xem | 2026-12-14 | `3fe7a02bdc0b` | 00023-qeg | 2026-11-14 | `c454191fb3ef` |
| 00113-jos | 2026-12-07 | `edd7abfaf572` |  | |  |

39 different images: 00040-vak and wuclean-1942 share one, 00032-jik and 00029-rat share another. On that day 00173-pac served and
00170-nod was the rollback. The policy protects only the images tagged `live` and `prev` and the newest two.

## 3. Old source files

The bucket `run-sources-stylemaitri-prod-260813-asia-south1` holds two archives of 2026-08-13 (71 MB each) from a deploy path that is no
longer used. They cost under one cent a month.

The rule below applies to every object in the bucket, so look first:

```bash
gcloud storage ls --long --recursive gs://run-sources-stylemaitri-prod-260813-asia-south1 --project=stylemaitri-prod-260813 --account=gaurav.gandhi1129@gmail.com
```

**Stop here.** Go on only when it lists those two archives and nothing else.

Deleted files stay recoverable, and billed, for 7 days, but only if the bucket has soft delete on. Check that next, on its
own; a retention of 0 or an empty answer means deleted files are gone at once **(unconfirmed field name)**:

```bash
gcloud storage buckets describe gs://run-sources-stylemaitri-prod-260813-asia-south1 --format="value(soft_delete_policy)" --project=stylemaitri-prod-260813 --account=gaurav.gandhi1129@gmail.com
```

**Cannot be undone, and it stays:** the rule applies to every future object in the bucket too, not only to the two
archives. A later `gcloud run deploy --source` (this bucket's purpose) would have its upload deleted after a day; once the
soft-delete window (if any) has passed, nothing can bring an object back. To stop it, remove the rule
(`gcloud storage buckets update gs://run-sources-stylemaitri-prod-260813-asia-south1 --clear-lifecycle --project=stylemaitri-prod-260813 --account=gaurav.gandhi1129@gmail.com`).

```bash
gcloud storage buckets update gs://run-sources-stylemaitri-prod-260813-asia-south1 --lifecycle-file=scripts/ops/run_sources_lifecycle.json --project=stylemaitri-prod-260813 --account=gaurav.gandhi1129@gmail.com
```

The rule deletes objects older than 1 day, so it also removes the two archives, usually within a day. To remove them at once:

```bash
gcloud storage rm gs://run-sources-stylemaitri-prod-260813-asia-south1/services/asa-stylist-api/1786636618.677224-41fe08d1e9614847a297ec12d23840c8.zip gs://run-sources-stylemaitri-prod-260813-asia-south1/services/asa-stylist-api/1786637193.823903-c87dc4e08c724d9d8417414a1c79e954.zip --project=stylemaitri-prod-260813 --account=gaurav.gandhi1129@gmail.com
```

## 4. Old secret versions

**Not decided by GG** (2027-01-01: only parts 1 and 3, at the billing relink). Do not run this part without his explicit go.

Six versions are free per billing account; each further one costs $0.06 a month. The service reads at least five secrets.
**Destroying a version cannot be undone.** List names and versions first; no value is shown:

```bash
gcloud secrets list --project=stylemaitri-prod-260813 --format="value(name)" --account=gaurav.gandhi1129@gmail.com
gcloud run services describe asa-stylist-api --region=asia-south1 --project=stylemaitri-prod-260813 --format="yaml(spec.template.spec.containers[0].env)" --account=gaurav.gandhi1129@gmail.com
# for each secret (an empty list or an error is a STOP, not "no versions"):
gcloud secrets versions list SECRET --project=stylemaitri-prod-260813 --filter="state!=DESTROYED" --account=gaurav.gandhi1129@gmail.com
```

A setting that reads a secret shows it under `secretKeyRef`: `name` is the secret, `key` is the version. `key: latest` means the version
created last (DEPLOY.md: all five are set that way). Never touch that one. An older version is unused when no kept revision has its
number as `key`. Check each kept revision:

```bash
gcloud run revisions describe REVISION --region=asia-south1 --project=stylemaitri-prod-260813 --format="yaml(spec.containers[0].env)" --account=gaurav.gandhi1129@gmail.com
```

It must print the list of settings. Nothing, `null` or an error means the check failed, **not** that nothing is used. This looks at one service only; list
the others, and check them the same way if there are any:

```bash
gcloud run services list --project=stylemaitri-prod-260813 --account=gaurav.gandhi1129@gmail.com
gcloud run jobs list --project=stylemaitri-prod-260813 --account=gaurav.gandhi1129@gmail.com
```

Then disable the version. This can be undone with `enable`:

```bash
gcloud secrets versions disable NUMBER --secret=SECRET --project=stylemaitri-prod-260813 --account=gaurav.gandhi1129@gmail.com
```

Only after the site has answered normally for a day, including one new start of the service, destroy it. **This cannot be undone:**

```bash
gcloud secrets versions destroy NUMBER --secret=SECRET --project=stylemaitri-prod-260813 --account=gaurav.gandhi1129@gmail.com
```

The `describe` commands also print the service's ordinary settings; run them on a private screen.
`asa-gemini-api-key` may be unused altogether. Deleting a whole secret cannot be undone either: only when no kept revision
refers to it.

## 5. Getting the image under 0.5 GB: proposal, not built

Contents of the 0.80 GB (compressed):

| Part | MB | Source |
|---|---|---|
| Search models (MiniLM, CLIP text, CLIP image) | 476 | measured, size of the same files in the Actions cache |
| 114 Python packages | 227 | sum of the published Linux packages; largest: pyarrow 50, onnxruntime 28, faiss 19, numpy 17 |
| Base system, app code, rest | about 100 | remainder |

| Option | Image after | Effort | Risk |
|---|---|---|---|
| A. Drop what the service never imports (streamlit, pytest, fastparquet, langchain-ollama) | about 0.77 GB (31 MB less) | small: split the requirements file; CI needs pytest from its own file | low |
| B. Only the CLIP image model from the bucket, loaded at the first photo | about 0.55 GB (rough) | medium | medium: the first photo search waits; misses the target alone |
| C. All models from the bucket at startup | about 0.33 GB | medium: download, checksum, tests, a fallback | medium to high: slower cold start, files use instance memory, a missing file stops the start |
| D. Models in a fixed base layer | 0.80 GB, but both images share 476 MB, so 1.1 GB together instead of 1.5 to 1.6 | medium: a separate, rarely built image that the policy must keep | low to medium |

Only C, or A with C (about 0.30 GB), gets under 0.5 GB. **Recommendation: do A when convenient and leave the rest.** With two images the
registry costs about $0.09 a month; A with C would save about 8 cents a month and make every cold start slower.
