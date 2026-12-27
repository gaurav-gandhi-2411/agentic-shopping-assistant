from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import (  # noqa: E402
    GENERATORS,
    RAW_PER_GEN,
    SCHEMA,
    SYSTEM,
    TARGETS,
    build_prompt,
    parse_array,
    parse_cli,
    post,
)

common.OLLAMA = common.OLLAMA_LOCALHOST  # the first pass used localhost

# usage: gen.py --work-dir DIR main | topup <spec.json>   (spec: {stratum: raw_per_gen})
R1, ARGS = parse_cli("R1 first-pass generation: main | topup <spec.json>")
mode = ARGS[0]
seed = 42 if mode == "main" else 43
out_path = R1 / ("raw_candidates.jsonl" if mode == "main" else "raw_candidates_topup.jsonl")
log_path = R1 / ("gen_calls.jsonl" if mode == "main" else "gen_calls_topup.jsonl")
total_t = sum(TARGETS.values())
if mode == "main":
    plan = {s: max(10, round(RAW_PER_GEN * t / total_t)) for s, t in TARGETS.items()}
else:
    plan = json.loads(open(ARGS[1], encoding="utf-8").read())
BATCH = 10

done: set[tuple[str, str, int]] = set()
if log_path.exists():
    for ln in log_path.read_text(encoding="utf-8").splitlines():
        d = json.loads(ln)
        if d["error"] is None:
            done.add((d["generator"], d["stratum"], d["call_idx"]))

opts = {"seed": seed, "temperature": 0.9, "num_predict": 2000}
for gen in GENERATORS:
    for stratum, n_raw in plan.items():
        ncalls = -(-n_raw // BATCH)
        for ci in range(ncalls):
            if (gen, stratum, ci) in done:
                continue
            prompt = build_prompt(stratum, BATCH, ci + (100 if mode != "main" else 0), budget_hint=True)
            body = {"model": gen, "stream": False, "options": opts,
                    "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}
            if gen.startswith("qwen3"):
                body["think"] = False
                body["format"] = SCHEMA  # think:false is ignored by this build (reasoning leaks into content, hits num_predict); schema-constrained output fixes it
            items: list[dict] = []
            err = None
            t0 = time.time()
            attempts = 0
            for attempts in range(1, 4):  # first try + at most 2 retries
                try:
                    r = post("/api/chat", body)
                    items = parse_array(r["message"]["content"])
                    err = None
                    break
                except Exception as e:  # noqa: BLE001
                    err = f"{type(e).__name__}: {e}"
                    body["options"] = {**opts, "seed": seed + attempts}  # new seed on retry (logged)
            dt = time.time() - t0
            with open(out_path, "a", encoding="utf-8") as f:
                for j, it in enumerate(items):
                    f.write(json.dumps({"generator": gen, "stratum": stratum, "call_idx": ci, "pos": j,
                                        "query": it["query"].strip(), "gen_hinglish": it.get("hinglish"),
                                        "gen_gender": it.get("gender"), "gen_has_budget": it.get("has_budget"),
                                        "topup": mode != "main"}, ensure_ascii=False) + "\n")
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"generator": gen, "stratum": stratum, "call_idx": ci, "seconds": round(dt, 2),
                                    "attempts": attempts, "n_items": len(items), "error": err,
                                    "ts": datetime.now(timezone.utc).isoformat()}) + "\n")
            print(gen, stratum, ci, round(dt, 1), attempts, len(items), err, flush=True)
print("DONE", flush=True)
