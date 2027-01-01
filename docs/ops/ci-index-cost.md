# GitHub runners never download from Cloud Storage

**Rule (GG, 2026-12-31): state the expected cloud cost of a workflow change, or of repeated CI runs, before
proposing it. Cost is a blocking check.**

**Rule (GG, 2027-01-01): no job on a GitHub runner downloads from Cloud Storage, also not on a cache miss. Limit: 0.**

## Why

The index bucket is in Mumbai. Google bills each GiB that leaves it for a GitHub runner at about $0.12; its free
allowance covers US regions only. Traffic to Cloud Run in Mumbai is free. Until this change each CI run fetched the
index twice: 340 MB in `backend` and 570 MB in `eval`. In December 2026 that was 229 + 199 + 179 download steps,
about 187 GB. With the refresh runs the bucket sent about 197 GB (183 GiB) to runners, an estimated $22.

## How it works now

| Job | Index | Google identity |
|---|---|---|
| CI `backend` | fixture index: 272 committed fixture rows, built in seconds by `scripts/ci/fixture_index.py` | none |
| CI `eval` | the real index named in `evals/index_pin.json`: Actions cache, else Hugging Face | none |
| Refresh `seed` | the same cache entry, else Hugging Face; later builds from Hugging Face | none |
| Refresh `publish`, publish=false | the previous build's manifest from Hugging Face | none |
| Refresh `preflight` | manifest from Hugging Face; the bucket is only listed | deployer, publisher |

- **The copy.** A private Hugging Face dataset, named in `evals/index_pin.json` with the commit. It has the folder
  layout of the bucket. It is free to store and to read. Each file is checked against its pinned sha256 after the download and after
  each restore from the cache.
- **The secret.** `HF_TOKEN`, a repository secret. Use a fine-grained token that can only read this one dataset. Without it a
  job that needs the copy stops with "the repository secret HF_TOKEN is missing". There is no fallback to Cloud Storage.
- **Three locks.** `tests/test_no_bucket_downloads.py` fails when a workflow, or any code in the folders a workflow runs
  from, can download from Cloud Storage. `GcsBuildStore` refuses to read an object.
  `scripts/ci/egress.py` has the limit 0: a recorded download makes each working `eval` of that month fail, and so
  does a record that cannot be read.
- **What still talks to the bucket on a runner** (metadata, no object content): a rollout lists a build before it uses it
  (`check_build_usable.py`, `rollout_checks.py`), publishing uploads and lists, retention sets dates
  (`expire_builds.py`). None of these runs in CI or in a normal deploy.
- **Publishing is switched off.** `publish=true` is refused, because a published build would not reach the copy and
  the next run would start from an outdated index. A later change must write the build to both places.
- **Tests.** Index tests carry `requires_index`. Those whose result depends on the real catalogue also carry
  `requires_full_index` and are skipped on the fixture. `eval` runs every index test on the real index, so none
  is lost.
- **When `eval` does its work.** Not when a pull request changes only `docs/`, `reports/`, `frontend/`, `ops/`,
  other workflows or `*.md`; and not when the same inputs were green before (a digest of all other files).
  The job itself always runs and decides; if `backend` failed, it fails too (a skipped job would count as passed). In these
  two cases, and only these, it is green without running a check. The second rests on an earlier green run of the
  same files; the first only shows that the pull request changes nothing that eval reads, not that master itself was green.
- **Dependabot and fork pull requests.** They get no secrets. With the index in master's cache
  they run every check. Without it `eval` fails: "index not cached; a maintainer must re-run after master's cache is
  warm". A green mark does not count for them: code of an earlier commit could have saved it.
- **Warming master's cache.** Start the CI workflow by hand on master (Actions > CI > Run workflow). It does not
  deploy. Then re-run the failed pull request. If the pin on master changed since that run, update the branch instead.
  If the pull request changes the pin itself, or if `backend` is red on master, a maintainer takes the change over into a branch of this repository.

## A new pinned index

Upload the files to the dataset from a local copy that matches the served index, then change `evals/index_pin.json`
(commit, key, size and sha256 of each file). Do not download the bucket for this.

## The Actions cache

- The seven files are 570 MB, at most 0.53 GiB of the repository's 10 GB. The cache key is the build id plus a digest
  of the pinned checksums.
- GitHub removes an entry that nobody read for 7 days, and the least recently read entries when the repository passes
  10 GB. The next run then downloads from Hugging Face again, at no cost.
- **The cache is less private than the dataset.** Anyone who can open a pull request can read master's cache. The index
  holds product data from public shop pages, including rows of four stores that the site does not show.

## Expected cost

| Case | Cloud Storage downloads | Cost |
|---|---|---|
| Any CI run, cache hit or miss | 0 | $0 |
| Any catalogue refresh with publish=false | 0 | $0 |
| One new pinned index | 0 | $0 |
