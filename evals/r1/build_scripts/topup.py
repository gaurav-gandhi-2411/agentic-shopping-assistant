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
    SCHEMA,
    SYSTEM,
    TARGETS,
    build_prompt,
    parse_array,
    parse_cli,
    post,
)

common.OLLAMA = common.OLLAMA_LOCALHOST  # the first pass used localhost
R1, _ = parse_cli("R1 first-pass top-up (seed 43)")

# Top-up (seed 43) for the quota gaps found in the first sample: Hinglish share (28% < 30%) and men under-representation.
# One Hinglish-focused call and one men-focused call per stratum per generator.
FOCUS = {
    "hinglish": "\n\nIMPORTANT OVERRIDE for this batch: ALL 10 queries must be written in Hinglish (Hindi in Roman script mixed with English), set hinglish=true; mix genders but at least 4 for men.",
    "men": "\n\nIMPORTANT OVERRIDE for this batch: ALL 10 queries are for MEN or boys (groom, brother, father, uncle, friend, husband...); make the male wearer explicit in each query (e.g. 'for my husband', 'groom's brother', 'mens sherwani'); set gender=men.",
}
seed = 43
out_path, log_path = R1 / "raw_candidates_topup.jsonl", R1 / "gen_calls_topup.jsonl"
done = set()
if log_path.exists():
    for ln in log_path.read_text(encoding="utf-8").splitlines():
        d = json.loads(ln)
        if d["error"] is None:
            done.add((d["generator"], d["stratum"], d["focus"]))
opts = {"seed": seed, "temperature": 0.9, "num_predict": 2000}
for gen in GENERATORS:
    for stratum in TARGETS:
        for fi, (focus, extra) in enumerate(FOCUS.items()):
            if (gen, stratum, focus) in done:
                continue
            prompt = build_prompt(stratum, 10, 100 + fi, budget_hint=True) + extra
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
                    body["options"] = {**opts, "seed": seed + attempts}
            dt = time.time() - t0
            with open(out_path, "a", encoding="utf-8") as f:
                for j, it in enumerate(items):
                    f.write(json.dumps({"generator": gen, "stratum": stratum, "call_idx": 100 + fi, "pos": j, "focus": focus,
                                        "query": it["query"].strip(), "gen_hinglish": it.get("hinglish"),
                                        "gen_gender": it.get("gender"), "gen_has_budget": it.get("has_budget"),
                                        "topup": True}, ensure_ascii=False) + "\n")
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"generator": gen, "stratum": stratum, "focus": focus, "seconds": round(dt, 2), "attempts": attempts,
                                    "n_items": len(items), "error": err, "ts": datetime.now(timezone.utc).isoformat()}) + "\n")
            print(gen, stratum, focus, round(dt, 1), attempts, len(items), err, flush=True)
print("DONE", flush=True)
