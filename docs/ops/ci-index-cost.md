# What CI may download from the index bucket

**Rule (GG, 2026-12-31): state the expected cloud cost of a workflow change, or of repeated CI runs, before
proposing it. Cost is a blocking check.**

## Why

The index bucket is in Mumbai. Google bills each GiB that leaves it for a GitHub runner at about $0.12; its free
allowance covers US regions only. Traffic to Cloud Run in Mumbai is free. Until this change each CI run fetched the
index twice: 340 MB in `backend` and 570 MB in `eval`. In December 2026 that was 229 + 199 + 179 download steps,
about 187 GB. With the refresh runs the bucket sent about 197 GB (183 GiB) to runners, an estimated $22.

## How it works now

| Job | Index | Bucket |
|---|---|---|
| `backend` | fixture index: 272 committed fixture rows, built in seconds by `scripts/ci/fixture_index.py` | never, it has no cloud identity |
| `eval` | the real index named in `evals/index_pin.json`, from the Actions cache | only when the cache does not have it |

- **Tests.** Index tests carry `requires_index`. Those whose result depends on the real catalogue also carry
  `requires_full_index` and are skipped on the fixture. `eval` runs every index test on the real index, so none
  is lost.
- **When `eval` does its work.** Not when a pull request changes only `docs/`, `reports/`, `frontend/`, `ops/`,
  other workflows or `*.md`; and not when the same inputs were green before (a digest of all other files). An
  "Update branch" that brings in only such files therefore skips it, and any other one finds the index in the cache.
  The job itself always runs and always decides, so the required check cannot pass by accident.
- **The pin.** The cache key is the build id plus a digest of the pinned checksums. To evaluate a newer index, change
  `evals/index_pin.json` (key, generation, size, sha256 of each file). That costs two downloads: one in the
  pull request and one on master, because master cannot read a pull request's cache.
- **The limit.** `scripts/ci/egress.py` adds up the downloads recorded this UTC month and stops the job before a
  download that would pass **5 GiB** (about $0.60). A record is an artifact whose name holds the byte count; it is
  written before the download starts, so a cancelled run counts too. A free metadata check comes first: while the bucket
  refuses (billing closed) nothing is recorded. If the records cannot be read, nothing is
  downloaded. Above the limit every working `eval` fails until the month ends, even with a cached index, so that it is
  noticed. The catalogue refresh uses the same record and limit. Two runs that start in the same minute can each pass the check; the next one then stops.

## Catalogue refresh

The refresh starts from the previous build (about 0.4 GB). The publish job leaves the build it published in the
Actions cache under `refresh-build-<build id>`, and the next run's seed job finds it there. The seed job always asks
the bucket which build is newest and checks every cached file against that build's manifest, so an old or altered copy
is never used. Only a miss reads the files from the bucket, within the same 5 GiB limit and with the same record. The
crawl positions, a small file, are read from the bucket on every run. Uploads to the bucket are unchanged.

## The Actions cache

- The seven files are 570 MB, at most 0.53 GiB of the repository's 10 GB. On 2026-12-31 the repository used 7.5 GB, of
  which 3.7 GB is one stale pip cache of pull request 158.
- GitHub removes an entry that nobody read for 7 days, and the least recently read entries when the repository passes
  10 GB. A working `eval` reads the index; a skipped one does not, so a week
  of documentation-only changes also loses it.
- A pull request reads master's entry and its own. If master has none, each open pull request downloads its own
  copy. After a quiet week, let one master run finish before updating several branches.
- Anyone who can open a pull request can read master's cache. The index holds public product data only.

## Expected downloads per month (estimate)

| Case | Downloads | GiB | Cost |
|---|---|---|---|
| Steady work, same index | 0 to 1 | 0 to 0.5 | $0 to $0.06 |
| One new pinned index | 2 | 1.1 | $0.13 |
| Cache lost with several branches open | up to 9, then the limit stops it | 5 | $0.60 |

Catalogue refresh, if it ran daily (30 runs a month, builds of about 0.4 GB):

| Case | Files read | GiB | Cost |
|---|---|---|---|
| Every run publishes, or nothing newer appears | first run only, plus crawl positions | about 0.5 | $0.06 |
| Cache lost once a week | 4 to 5 | about 2 | $0.24 |
| Without the cache | 30 | 11 to 14 | $1.30 to $1.70 |

A build stays in the cache for 7 days after its last use, so daily runs hold about 7 builds, 2.5 to 3.4 GB.
With today's 7.5 GB that passes 10 GB, and GitHub then removes the entries that were read least recently. Deleting the stale
3.7 GB pip cache first avoids it.
A run that does not publish restores the same build again and adds nothing.

The first CI run after this change is a cache miss and downloads 0.53 GiB.
