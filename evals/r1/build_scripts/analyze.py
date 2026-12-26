from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import parse_cli  # noqa: E402
from consensus import JUDGES, agreement, consensus_for, load_judges  # noqa: E402

# Judge agreement over the whole screened pool + consensus summary of the ORIGINAL 300 (what the old set looked like under the new measure)
R1, _ = parse_cli("R1 judge agreement statistics (judge_stats.json)")
IN = R1 / "in"
J = load_judges(R1)
ids = [json.loads(x)["cand_id"] for x in (R1 / "screen_input700.jsonl").read_text(encoding="utf-8").splitlines()]
orig = [json.loads(x) for x in (IN / "queries.jsonl").read_text(encoding="utf-8").splitlines()]
ag = agreement(J, ids)
ag300 = agreement(J, [q["cand_id"] for q in orig])
cons300 = [consensus_for(q["cand_id"], J) for q in orig]
g = Counter(c["gender"] for c in cons300)
spec = sum(g[k] for k in ("women", "men", "kids", "mixed"))
out = {"n_screened": len(ids), "n_judge_failures": {m: sum(1 for c in ids if J[m].get(c) is None) for m in JUDGES},
       "agreement_all_screened": ag, "agreement_original_300": ag300,
       "original300_consensus": {"gender_counts": dict(g), "n_specified": spec,
                                 "women": round(g["women"] / spec, 4), "men": round(g["men"] / spec, 4),
                                 "kids_mixed": round((g["kids"] + g["mixed"]) / spec, 4),
                                 "validity": dict(Counter(c["validity"] for c in cons300)),
                                 "hinglish": dict(Counter(map(str, (c["hinglish"] for c in cons300)))),
                                 "has_budget": dict(Counter(map(str, (c["has_budget"] for c in cons300))))},
       "pool_consensus_gender": dict(Counter(consensus_for(c, J)["gender"] for c in ids)),
       "pool_consensus_validity": dict(Counter(consensus_for(c, J)["validity"] for c in ids))}
(R1 / "judge_stats.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\r\n")
print(json.dumps(out, indent=1))
