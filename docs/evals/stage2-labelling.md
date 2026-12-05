# Stage-2 retrieval labelling: judges, agreement and what the numbers mean

## Purpose

The stage-2 retrieval eval scores search variants against graded relevance labels (0/1/2) on 961
(query, candidate) items from 57 queries with frozen pools. No human labelled them. This document
records who labelled them, with what rubric, how well the three labellers agree, and exactly
which computation each quoted agreement figure (0.866, 0.700) comes from, so a downstream gate can
cite one definition.

**Caveat first: these are LLM-consensus labels (three model families), not human ground truth.**
High inter-judge agreement shows the judges apply the rubric consistently with each other. It
does not show the labels match what a shopper or a human annotator would say, and judges that
share biases agree with each other for the wrong reason. No human-agreement study has been run.

## Judges and models

Names are as in the files (`labels_<judge>.json`).

| judge | model family | how it labelled |
|---|---|---|
| `claude` | Anthropic | blind labelling of 10 text "packets" (labels only, no reasons) by a Claude session, imported afterwards; the exact model id is not recorded in the run artifacts |
| `gpt-oss-120b` | OpenAI | Groq API (`openai/gpt-oss-120b`), one call per query, temperature 0, seed 42, reasoning_effort low |
| `qwen3.8-27b` | Alibaba | Groq API, one call per query, temperature 0, seed 42, reasoning_effort "none" (README flags that as unverified for this preview model) |

Scale and data, verified by reading the files (script below fails if any of this is violated):
three files, each a flat map `"<query_id>:<article_id>" -> label`, identical key sets,
**n = 961 items, 57 queries, 3 judges, labels in {0, 1, 2}, 0 missing, 0 invalid values**.
Judges saw title, price, category, colour and a 150-char description in a per-(query, seed)
shuffled order, with store names scrubbed; never the store, system rank, gender column or variant
(per `evals/retrieval/README.md` on branch `feat/v4-retrieval-eval`, commit
a6806cf96b9d0a99629f019f583b868fbe7667d0 -- not yet on master).

## Rubric

Verbatim from `evals/retrieval/rubric.md` on that branch (sha256
`07a2bfac4179a352c22e1f44170396bd7ff10858886b0a0e9f7d206de658eec0`). The Claude packets carry a
byte-identical rubric block (sha256 prefix `6a7bdecde058b399`, per the README's check).

```
You are grading product search results for an Indian fashion shopping assistant.
For one shopper query and a numbered list of candidate products, give EACH product a graded
relevance label for that query. Judge only what is shown (title, price, category, colour,
description). Do not reward a product for being popular or pretty; judge fit to the query.

Labels:

2 = clearly satisfies the query. Right gender (or gender-neutral when the query names none),
    right category / product type, suits the stated occasion, matches the stated colour if the
    query names one, and costs at most the stated budget if the query gives one.

1 = partially satisfies. Right gender and plausibly the right category, but at least one of:
    the colour differs from the stated colour; the price is above the budget by at most 25%;
    the occasion fit is only loose (for example everyday wear for a wedding); the title and
    description are too vague to confirm the category.

0 = does not satisfy. Any of: clearly the other gender; wrong category (not the garment or
    accessory asked for, a kids item, an unstitched fabric piece); clearly unsuitable for the
    occasion (sleepwear, swimwear for a wedding); price more than 125% of the stated budget.

Rules:
- A stated gender is a hard constraint: an item clearly for the other gender is always 0.
- A stated budget is a ceiling: up to 25% over is a 1, beyond that is a 0. Cheaper is never worse.
- A stated colour mismatch caps the label at 1 (never 2).
- If the query names no gender, items for any gender can be 2 when otherwise fitting.
- Hindi/Hinglish words mean what they mean in India (shaadi = wedding, ke liye = for, chahiye =
  want/need, se kam = less than).
- Label every number in the list. Do not skip any.

Output exactly one JSON object and nothing else:
{"labels": {"1": 2, "2": 0, ...}, "reason": "at most 15 words"}
```

## Calibration

Taken from the README's stage-2 log (branch commit above); these 20-item figures are quoted, not
recomputed here (the per-judge calibration labels live in `cache.jsonl` and
`claude_packets/labels_cal_claude.json`, untracked).

- 20 calibration items (4 synthetic queries x 5 hand-labelled candidates built from the rubric).
- Per-judge exact agreement with the hand labels: gpt-oss-120b 20/20, claude 19/20, qwen3.8-27b
  17/20 (qwen missed the original >= 18/20 criterion; the gate ruling of 2026-11-19 kept only the
  architect's gate: stop if any judge pair has kappa < 0.4).
- Calibration pair kappas (n = 20): claude/gpt-oss 0.921, claude/qwen 0.839, gpt-oss/qwen 0.764
  (quadratic 0.966, 0.934, 0.899). Krippendorff alpha (ordinal) 0.915, CI [0.741, 1.000]. Gate
  passed (minimum 0.764 >= 0.4). n = 20 is too small for these to bound the main-run agreement.
- The main-run Claude packets carry a rubric block byte-identical to the calibration packet's
  (README's check). I did not audit whether any labels were edited after import; the label files
  are taken as given (hashes below).
- `relabel/` (194 items, with its own `relabel_rubric.md`) belongs to a **separate**
  exercise (consensus re-judging of stored strict-gold labels, keys `gold_NNN:*`). Its items do
  not overlap the 961 stage-2 items (0 shared keys, checked) and it is not part of any number below.

## Agreement (n = 961 items, 3 judges, 57 queries)

Computed by `evals/retrieval/label_agreement.py`; 95% percentile bootstrap CIs resample items
with replacement, 10,000 resamples, seed 42. Raw output: `docs/evals/stage2-labelling.json`.

Krippendorff's alpha, all three judges (every item rated by all three):

| metric | alpha | 95% CI | n |
|---|---|---|---|
| nominal | 0.700 | [0.671, 0.729] | 961 |
| ordinal | 0.866 | [0.848, 0.884] | 961 |

Pairwise Cohen's kappa (each pair, same 961 items):

| pair | exact | kappa (unweighted) [95% CI] | kappa (quadratic) [95% CI] | n |
|---|---|---|---|---|
| claude / gpt-oss-120b | 755/961 | 0.658 [0.621, 0.695] | 0.842 [0.817, 0.866] | 961 |
| claude / qwen3.8-27b | 808/961 | 0.753 [0.718, 0.787] | 0.894 [0.876, 0.911] | 961 |
| gpt-oss-120b / qwen3.8-27b | 781/961 | 0.692 [0.655, 0.729] | 0.866 [0.841, 0.888] | 961 |

Confusion matrices (rows first judge, cols second; labels 0/1/2): claude/gpt-oss
`[[368,1,15],[77,53,92],[2,19,334]]`; claude/qwen `[[338,43,3],[25,124,73],[0,9,346]]`;
gpt-oss/qwen `[[351,90,6],[3,42,28],[9,44,388]]`. Almost all disagreement is at the 0/1 and 1/2
boundaries; two-grade disagreements are 17, 3 and 15 items respectively.

### Definitions

- **Alpha** = 1 - D_o / D_e. Coincidence matrix o_cd = sum over items of (n_uc n_ud - [c=d] n_uc)
  / (m_u - 1), n_c = sum_d o_cd, n = sum_c n_c, D_o = sum o_cd delta_cd / n, D_e = sum n_c n_d
  delta_cd / (n (n - 1)). Items with m_u < 2 ratings would be dropped (none here).
- **Nominal** delta_cd = 1 if c != d else 0.
- **Ordinal** delta_cd = (sum_{g=c..d} n_g - (n_c + n_d) / 2)^2 with n_g the marginal frequency of
  grade g (Krippendorff's ordinal metric). It depends on the observed marginals; with the
  data's middle grade rarer than the extremes, 0<->2 gets a large distance and 0<->1, 1<->2 get
  small ones, which is why ordinal alpha is far above nominal.
- **Kappa** = 1 - sum(w o) / sum(w e), e = outer product of marginals / n; w = 1[i != j]
  (unweighted) or (i - j)^2 / (k - 1)^2 with k = 3 (quadratic).

### Implementation checks

- Hand-computed toy cases (in `tests/test_label_agreement.py`): nominal alpha on units
  (0,0),(1,1),(0,1) = 4/9; ordinal alpha on units (0,0),(2,2),(0,1),(1,2) = 17/24; kappa toy cases
  0.5 and (quadratic) 2/3. All pass.
- The repo already has an independent implementation, `evals/retrieval/agreement.py` (branch
  `feat/v4-retrieval-eval`, sha256 `5fbee8768bb08a1c5fba7a403fd278929a70e36671287a0894ba140f5876f2ff`).
  It was run on the same data (loaded read-only, no bytecode written): **identical to full float
  precision** for ordinal alpha (0.866457842376853) and all six pairwise kappas. The legacy
  `eval/consensus_labeling.py` has a nominal-only alpha for a different task (20 calibration
  looks, string buckets) and was not run. The reference has no nominal alpha; our nominal value
  0.700156 is hand-checked on toys only, not cross-checked against a second implementation.

## Label distribution (0 / 1 / 2)

| judge | 0 | 1 | 2 |
|---|---|---|---|
| claude | 384 | 222 | 355 |
| gpt-oss-120b | 447 | 73 | 441 |
| qwen3.8-27b | 363 | 176 | 422 |
| **consensus** | 397 | 150 | 414 |

gpt-oss-120b rarely uses the middle grade (73 vs 222 for claude): a judge-specific use of the
scale, not a defect, but it is the main source of 0/1 and 1/2 disagreement.

Consensus derivation (`consensus()` in the script, same rule as `aggregate_item` in
`agreement.py`): strict-majority label of the three judges; with no strict majority the median.
With three judges and labels 0/1/2 a "tie" can only be the 0/1/2 three-way split, whose median is
1. Counts: unanimous 697 (72.5%), 2-of-3 majority 253 (26.3%), three-way split 11 (1.1%, resolved
to 1 by median). Per the README, a sensitivity run excluding the 11 ties exists for the primary
metric; it is not reproduced here.

## Which computation produced 0.866 and 0.700

Both reproduced exactly from the 961 x 3 data (alpha values to 6 d.p.: 0.866458 and 0.700156):

- **0.866 = Krippendorff's alpha, ordinal metric, all 3 judges, all 961 items, graded 0/1/2.** It
  is the "Krippendorff alpha (ordinal) 0.866, bootstrap 95% CI [0.848, 0.884]" line in the
  stage-2 README, and our recompute gives [0.848, 0.884]. (The README does not say how many
  bootstrap resamples; our 10,000 at seed 42 gives the same interval to 3 d.p.)
- **0.700 = Krippendorff's alpha, nominal metric, same 3 judges, same 961 items, same graded
  labels** (0.700156, CI [0.671, 0.729]).

So the two figures are the same data and the same estimator with a different distance function;
they do not disagree, they answer different questions (nominal: any grade mismatch counts the
same; ordinal: a 0-vs-2 miss counts far more than 0-vs-1). Other definitions tested on the same
data, none of which is either figure:

| definition | value |
|---|---|
| 3 raters, graded, interval (squared grade difference) | 0.8665 (coincidentally within 1e-4 of ordinal) |
| 3 raters, binary relevant = label >= 1, nominal | 0.804 |
| 3 raters, binary relevant = label == 2, nominal | 0.787 |
| ordinal, pair claude/gpt-oss | 0.843 |
| ordinal, pair claude/qwen | 0.893 |
| ordinal, pair gpt-oss/qwen | 0.866 (0.86606) |
| nominal, pair claude/gpt-oss / claude/qwen / gpt-oss/qwen | 0.653 / 0.752 / 0.690 |

Two near-collisions to be aware of: the quadratic-weighted kappa of gpt-oss/qwen is also
0.866 (0.8656), and so is its 2-rater ordinal alpha (0.8661), and the 3-rater interval alpha is
0.8665. A figure quoted as bare "0.866" is therefore ambiguous; it should always carry its
definition. The 194-item subset is not a subset of the 961 (disjoint key spaces, see Calibration),
so it cannot be the origin of either figure; the repo's other "0.866" (config.yaml, eval/README.md:
strict P@5 0.874 -> 0.866) is an unrelated precision figure.

I did not find a separate "reranker gate" document in the repo that defines 0.866 differently;
the only agreement-definition source found is the stage-2 README above. If #146 uses a different
definition, it is not discoverable from the files read.

## Recommended citation for #146

Cite with the definition and CI, and report nominal next to it since both are cheap and the gap is
informative:

> LLM-consensus labels (3 model families: Anthropic, OpenAI, Alibaba); Krippendorff's alpha
> (ordinal) = 0.866 [95% CI 0.848, 0.884], n = 961 items (nominal alpha = 0.700 [0.671, 0.729]);
> definition and regeneration command: `docs/evals/stage2-labelling.md`. Not human ground truth.

The 0.866 vs 0.700 difference is a definition difference only, so there is no reason to cite
nothing; just never quote either number without the metric name.

## Regenerate

Needs numpy only; inputs are the untracked run directory (read-only). Seed 42.

```
python -I evals/retrieval/label_agreement.py --data-dir <path>/reports/wave1b/v4e --out docs/evals/stage2-labelling.json
python -I evals/retrieval/label_agreement.py --data-dir <path>/reports/wave1b/v4e --reference-impl <path-to>/evals/retrieval/agreement.py
pytest tests/test_label_agreement.py
```

The second form also runs the existing `agreement.py` (branch `feat/v4-retrieval-eval`) and
prints a side-by-side comparison. The committed JSON was generated with both options.

## Input provenance

The run directory is untracked, so there is no commit SHA for the inputs; content hashes instead
(sha256 of `labels_<judge>.json`; the three files are the same size, 25,015 bytes):

| file | sha256 |
|---|---|
| `labels_claude.json` | `2a93ca2cfbc99c22f39335cdc473d5708677dd07ebc891194183e0a9f3d99147` |
| `labels_gpt-oss-120b.json` | `b1a4b873a61a40410529149289646cec3bb456457a505c01026cd182bc3bdbf0` |
| `labels_qwen3.8-27b.json` | `d70692841a7a64096d372570bdc7c209f17c365f738284307e5387d258693aab` |

## Limits

- LLM-consensus only; no human agreement measured. Judges share training-data and
  rubric-reading biases that agreement statistics cannot detect.
- Items are clustered within 57 queries; the bootstrap resamples items, so the CIs treat items
  as independent and are probably somewhat narrow. A query-level bootstrap was not run.
- Alpha / kappa measure agreement on the full graded scale including easy items (the
  unanimous 72.5%); agreement on the hard middle-grade items is lower than the headline suggests.
