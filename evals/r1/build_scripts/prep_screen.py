from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import parse_cli  # noqa: E402

R1, _ = parse_cli("R1 screen input: whole candidate pool")
IN = R1 / "in"

# Screen set = the ENTIRE candidate pool (existing 822 + new top-up-2 survivors); the original 300 first, then new, then the rest.
orig = [json.loads(x) for x in (IN / "queries.jsonl").read_text(encoding="utf-8").splitlines()]
old = [json.loads(x) for x in (IN / "pool_after_topup.jsonl").read_text(encoding="utf-8").splitlines()]
new = [json.loads(x) for x in (R1 / "pool_topup2_new.jsonl").read_text(encoding="utf-8").splitlines()]
first = {q["cand_id"] for q in orig}
rows = [p for p in old if p["cand_id"] in first] + new + [p for p in old if p["cand_id"] not in first]
assert len({r["cand_id"] for r in rows}) == len(rows) == len(old) + len(new)
(R1 / "screen_input.jsonl").write_text(
    "\n".join(json.dumps({"cand_id": r["cand_id"], "query": r["query"]}, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
print(len(rows), "orig300", len(first), "new", len(new), "old_rest", len(old) - len(first))
