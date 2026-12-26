from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import parse_cli  # noqa: E402

R1, _ = parse_cli("R1 screen input: reduced 700-query scope")
IN = R1 / "in"

# Screen scope reduced (reported deviation): the 522 old-pool candidates not in the original 300 are replacement RESERVE only.
# Screen = original 300 + 250 new top-up-2 + a seed-42 random reserve of 150 of the 522 old-pool leftovers  = 700.
full = [json.loads(x) for x in (R1 / "screen_input.jsonl").read_text(encoding="utf-8").splitlines()]
orig = {json.loads(x)["cand_id"] for x in (IN / "queries.jsonl").read_text(encoding="utf-8").splitlines()}
new = {json.loads(x)["cand_id"] for x in (R1 / "pool_topup2_new.jsonl").read_text(encoding="utf-8").splitlines()}
head = [r for r in full if r["cand_id"] in orig] + [r for r in full if r["cand_id"] in new]
rest = sorted((r for r in full if r["cand_id"] not in orig and r["cand_id"] not in new), key=lambda r: r["cand_id"])
random.Random(42).shuffle(rest)
sel = head + rest[:150]
assert len(sel) == 700 and len({r["cand_id"] for r in sel}) == 700
(R1 / "screen_input700.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sel) + "\n", encoding="utf-8")
print(len(head), len(rest), len(sel))
