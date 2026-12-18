# Mutation proof and budget-grid re-run at 4d59748

## Mutation proof (test from 5870ef0)

Test: `tests/test_phase_b_gender_slot_coherence.py::TestBridalAccessorySlotHermetic::test_over_budget_bridal_jewellery_is_never_picked`.

- Unmutated: 1 passed.
- Mutation: in `src/agents/outfit/composer.py` `_score_candidates`, the post-retrieval gate
  `if budget_remaining is not None:` changed to `if False and budget_remaining is not None:`
  (one-line edit). Result: the test FAILED:

```
>       assert acc is not None and acc["article_id"] == "CHEAP", acc
E       AssertionError: {'_role': 'complement', '_slot': 'accessory', 'article_id': 'DEAR', 'colour': None, ...}
E         - CHEAP
E         + DEAR
```

- Mutation reverted by hand; `git status --short` and `git diff --stat` empty; test passes again.
- Selection `tests/test_outfit_budget_composition.py tests/test_phase_b_gender_slot_coherence.py`
  (no test file has "bridal" in its name): 199 passed (ENCODER_BACKEND=torch, HF offline; with the
  default ONNX backend 11 real-index tests error because `onnx_models/` is not exported in this worktree).

## Budget grid at 4d59748

Output: `budget_grid_4d59748.json` (header + 36 rows). Offline: `run_grid` from
`scripts/outfit_budget_grid.py`, no LLM call, no network, no .env loaded; index
`agentic-shopping-assistant/data/processed/unified`.

- Cells with >= 3 cards: 30/36. Cells over budget: 0/36. Joint-to-greedy fallbacks: 0.
- Cell ids changed vs the earlier scratch grid (executor scratch `grid.json`, 03:34, before 5870ef0,
  not committed): 10/36. Runtime 70.0 s including index load.
