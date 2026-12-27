# R1 failure study: query set and pre-registration

Status: pre-registered 2026-12-20, committed before any pipeline run on these queries. The files below
are frozen. A change to any of them, or to the rules in this file, needs a new architect decision
recorded here with its date, made before the run it applies to.

## Purpose

R1 measures how StyleMaitri's live pipeline fails on realistic Indian wedding and festive shopper
queries. It produces a failure taxonomy with counts and the 10 worst transcripts per class. R3 fixes
are then judged on queries that the taxonomy never saw.

## Files (sha256 of the bytes in this directory)

| file | rows | sha256 |
|---|---|---|
| `final_300.jsonl` | 300 | `81bfe57fb4c537c139e4708bd01a5837ea26b97da1dd772beeea638ccee9c1ad` |
| `dev_120.jsonl` | 120 | `0c26586695a554c7c186bce0ac6391aae9a8352b41597846223e03b6660c723b` |
| `heldout_180.jsonl` | 180 | `0ff5942d724020d21242f5f66a4437b1b375a1ece9bb7f6efc701e3ccf15d716` |
| `split_manifest.json` | - | `66071d3405d3223fb0a3741521dc4f27497b969568e5a34304ca6ef8c78442c3` |
| `judge_prompt.txt` | - | `b1c3808390480c002c10d9431232da59ffd3b537df893a608bb8ee3aa86ed719` |

Also kept as the record:
- the three judges' verdicts: `judge_qwen25_14b.jsonl`, `judge_gemma2_9b.jsonl` and `judge_llama31_8b.jsonl`;
- the agreement statistics: `judge_stats.json`;
- the generation and judge configuration: `gen_config.json`;
- every swap made to meet the gender quota: `swaps_log.jsonl`;
- the full build report: `summary.md`.

`.gitattributes` keeps every byte exact, so the hashes hold on every platform.

## How the set was built (local only, $0)

- **Generation:** two local generators (llama3.1:8b and qwen3:30b-a3b on Ollama) produced realistic shopper
  messages for 8 categories: single_function 45, multi_function 40, region_community 40, budget 40,
  body_fit 30, colour_theme 30, family_role 35, guest_type 40.
- **Deduplication:** exact duplicates, then semantic duplicates (bge-m3, cosine >= 0.90).
- **Seeds:** the first sample used seed 42.
- **Screen:** three local judges (qwen2.5:14b, gemma2:9b, llama3.1:8b) screened the queries blind, at
  temperature 0. A label needed 2 of 3 judges to agree.
- **Recorded miss and its correction:**
  - The first set was recorded as missing the gender quota (women 35.1% against a target of 45%), based on a
    heuristic tagger.
  - The judges' consensus on that same set showed women at 50.7%, so the miss was an artefact of the tagger.
  - The rebalance (top-up seed 44, then a seed-42 re-sample) made 11 swaps and kept 289 of the original 300.
  - Details are in `summary.md`.
- **Acceptance, measured on judge consensus (gender-specified n = 225):**
  - women 45.8%, men 39.6%, kids and mixed 14.7%, against 45 ± 2 / 40 ± 3 / 15 ± 3;
  - every category exactly on target;
  - Hinglish 34.3% (target >= 30%);
  - explicit budget 54.3% (target >= 25%);
  - 0 incoherent queries.
- **Judge agreement (Fleiss kappa):**

  | field | kappa |
  |---|---|
  | gender | 0.80 |
  | has_budget | 0.99 |
  | budget_inr | 1.00 |
  | hinglish | 0.68 |
  | category | 0.33 |

  The judges' category matches the intended category for only 33.7% of queries.

## Split

The 120 development queries and 180 held-out queries were split with seed 42. The split is stratified by
category x consensus gender group (women / men / kids and mixed / unspecified) x Hinglish, using
largest-remainder allocation in each cell. Per-cell counts are in `split_manifest.json`.

## Rules for the runs (pre-registered)

1. **Only the 120 development queries run** until the R3 fixes exist. The 180 held-out queries are not run,
   read for analysis or used for prompt or code changes before then.
2. **Shared Groq key:**
   - Run at most 40 prompts per UTC day, on gpt-oss-20b only, with at most 100K tokens per UTC day.
   - Start only after that UTC day's canary has completed and the prod logs show a clean 15-minute window.
   - Stop at once on any prod fallback (gpt-oss-120b or qwen) or any 429.
   - Never fall back to another model.
3. **The failure taxonomy is built from the 120 development transcripts only.**
4. **How the taxonomy is sliced** (architect decision, 2026-12-20):
   - Slice it by failure class and by the attributes the judges agree on reliably: gender (kappa 0.80) and
     explicit budget (kappa 0.99).
   - Do NOT slice it by intended category, because judge agreement on category is only 33.7%. Category is
     reported as descriptive only.
5. **All R3 fixes are evaluated on the untouched 180 held-out queries,** using the rubric, judges and
   baseline that are pre-registered before that evaluation.

## Deviations recorded during the build

- The judges screened 700 queries, not the whole 1,072-query pool: the original 300, the 250 new
  candidates and a seed-42 reserve of 150. The 372 queries that were not screened were never eligible.
- The judge client switched from `localhost` to `127.0.0.1` part-way through. It was the same server
  with the same options.
- GPU kernels are not guaranteed to give bit-identical results, so a re-run could flip a few borderline
  labels. The committed verdict files are the record.
- The build scripts were not committed at registration, because they held machine-specific paths.
  They were added to `build_scripts/` on 2026-12-26, with each path replaced by a `--work-dir` argument and
  with prompts, seeds, thresholds and model options unchanged. The configuration is in
  `gen_config.json`.

## Regenerate and verify

The scripts are in `build_scripts/`. Each Python command-line script takes `--work-dir DIR`
(`run_judges.sh` takes `DIR` as its argument). They write only to that directory and refuse one
inside `evals/r1/`.

**Split: deterministic and offline, from the committed `final_300.jsonl`.** From the repository root
(Git Bash or any POSIX shell):

```bash
mkdir -p ../r1-verify
cp evals/r1/final_300.jsonl ../r1-verify/
python evals/r1/build_scripts/split.py --work-dir ../r1-verify
sha256sum ../r1-verify/dev_120.jsonl ../r1-verify/heldout_180.jsonl ../r1-verify/split_manifest.json
```

The three hashes must equal the pins in the table above. `tests/test_r1_build_scripts.py` checks
this.

**Re-sample (`resample.py`): cannot be run from the repository alone.** It needs intermediate files
that are not committed: the candidate pool (`in/pool_after_topup.jsonl`, `pool_topup2_new.jsonl`),
the original queries (`in/queries.jsonl`) and the screen input (`screen_input700.jsonl`), besides the
committed judge verdict files.

**Generation and judging: will not reproduce the pinned hashes.** They need a local Ollama server
and are not bit-identical across GPU runs. The committed files stay the record.

### Order of the original run

This is reconstructed from the code and from the names, timestamps and contents of the original
work files. The scripts do not run end to end: some files were copied or renamed by hand. `FIRST`
and `SECOND` are two separate work directories. `common.py` and `consensus.py` are shared modules.

**First pass** (`--work-dir FIRST`):

1. `gen.py main`
2. `process.py`
3. By hand: copy `process_result.json` to `process_result_first_pass.json`. `finalize.py` reads it
   and no script writes it. The original run also kept `queries_first_pass.jsonl` and
   `dedupe_log_first_pass.jsonl`, copies of the step 2 outputs that no script reads.
4. `topup.py`
5. `process.py topup`
6. `finalize.py`, which writes `gen_config.json`.

**Second pass** (`--work-dir SECOND`):

1. By hand: copy `queries.jsonl`, `pool_after_topup.jsonl`, `embed_cache.json` and
   `dedupe_log.jsonl` (no script reads this last one) from `FIRST` to `SECOND/in/`.
2. By hand: copy `FIRST/gen_config.json` to `SECOND/in/gen_config_r1.json` (renamed). `summary.py`
   reads it.
3. By hand: copy `evals/r1/judge_prompt.txt` to `SECOND/`. `judge.py` reads it and no script writes
   it.
4. `gen2.py a '<calls per category, as JSON>'`. The counts used are in `gen_config.json` under
   `topup2`.
5. `dedupe2.py`, then `prep_screen.py`.
6. `judge.py` was first run on `screen_input.jsonl` (all 1,072 queries), then stopped when the screen
   was reduced to 700. The exact commands of that first run are unknown.
7. `prep_screen2.py`, then `run_judges.sh SECOND`.
8. `analyze.py` (writes `judge_stats.json`), `resample.py`, `split.py`, `summary.py`.

Unknown: the commands used for the hand copies. The first pass's `summary.md` was also modified
after `finalize.py` wrote it, and how is unknown. One-off timing and probe scripts from the build
are not in `build_scripts/`.
