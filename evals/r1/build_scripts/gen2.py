from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    GENERATORS,
    SCHEMA,
    SYSTEM,
    TARGETS,
    build_prompt,
    parse_array,
    parse_cli,
    post,
)

# Top-up 2 (seed 44): women-targeted batches, same system prompt/options/schema as r1/topup.py.
# usage: gen2.py --work-dir DIR <tag> <calls_per_stratum_json>   e.g. gen2.py a '{"single_function":2,...}'
WOMEN = ("\n\nIMPORTANT OVERRIDE for this batch: ALL 10 queries are for WOMEN or girls (bride, sister, mother, bhabhi, "
         "friend, cousin, wife...); make the female wearer explicit in each query (e.g. 'for my sister', "
         "'bride's mother', 'womens lehenga'); set gender=women.")
seed = 44
R1, ARGS = parse_cli("R1 top-up 2 (seed 44): <tag> <calls_per_stratum_json>")
tag = ARGS[0]
plan = json.loads(ARGS[1])
out_path, log_path = R1 / "raw_candidates_topup2.jsonl", R1 / "gen_calls_topup2.jsonl"
done = set()
if log_path.exists():
    for ln in log_path.read_text(encoding="utf-8").splitlines():
        d = json.loads(ln)
        if d["error"] is None:
            done.add((d["generator"], d["stratum"], d["call_idx"]))
sd = seed if tag == "a" else seed + 100  # tag b = extra round only if a measured deficit needs it (reported if used)
opts = {"seed": sd, "temperature": 0.9, "num_predict": 2000}
base = 200 if tag == "a" else 300
for gen in GENERATORS:
    for stratum in TARGETS:
        for ci in range(plan.get(stratum, 0)):
            cidx = base + ci
            if (gen, stratum, cidx) in done:
                continue
            prompt = build_prompt(stratum, 10, cidx, budget_hint=True) + WOMEN
            body = {"model": gen, "stream": False, "options": opts,
                    "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}
            if gen.startswith("qwen3"):
                body["think"] = False
                body["format"] = SCHEMA
            items, err, attempts, t0 = [], None, 0, time.time()
            for attempts in range(1, 4):
                try:
                    items = parse_array(post("/api/chat", body)["message"]["content"])
                    err = None
                    break
                except Exception as e:  # noqa: BLE001
                    err = f"{type(e).__name__}: {e}"
                    body["options"] = {**opts, "seed": sd + attempts}
            dt = time.time() - t0
            with open(out_path, "a", encoding="utf-8") as f:
                for j, it in enumerate(items):
                    f.write(json.dumps({"generator": gen, "stratum": stratum, "call_idx": cidx, "pos": j, "focus": "women",
                                        "query": it["query"].strip(), "gen_hinglish": it.get("hinglish"),
                                        "gen_gender": it.get("gender"), "gen_has_budget": it.get("has_budget"),
                                        "topup": True, "topup2": True, "tag": tag}, ensure_ascii=False) + "\n")
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"generator": gen, "stratum": stratum, "call_idx": cidx, "focus": "women", "tag": tag,
                                    "seed": sd, "seconds": round(dt, 2), "attempts": attempts,
                                    "n_items": len(items), "error": err, "ts": datetime.now(timezone.utc).isoformat()}) + "\n")
            print(gen, stratum, cidx, round(dt, 1), attempts, len(items), err, flush=True)
print("DONE", flush=True)
