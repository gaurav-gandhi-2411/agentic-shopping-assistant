from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TARGETS, parse_cli, post  # noqa: E402

# usage: judge.py --work-dir DIR <model> <screen_input.jsonl>   (blind: only the query text is sent)
R1, ARGS = parse_cli("R1 blind judge: <model> <screen_input.jsonl>")
model, inp = ARGS[0], ARGS[1]
raw = (R1 / "judge_prompt.txt").read_text(encoding="utf-8")
sys_part = raw.split("=====SYSTEM=====\n")[1].split("=====USER=====\n")[0].strip()
user_tpl = raw.split("=====USER=====\n")[1].strip()
PROMPT_SHA = hashlib.sha256(raw.encode("utf-8")).hexdigest()

SCHEMA = {
    "type": "object",
    "properties": {
        "validity": {"type": "string", "enum": ["valid_in_scope", "valid_oos", "incoherent"]},
        "class": {"type": "string", "enum": list(TARGETS)},
        "gender": {"type": "string", "enum": ["women", "men", "kids", "mixed", "unspecified"]},
        "has_budget": {"type": "boolean"},
        "budget_inr": {"type": ["integer", "null"]},
        "hinglish": {"type": "boolean"},
    },
    "required": ["validity", "class", "gender", "has_budget", "budget_inr", "hinglish"],
}
safe = model.replace(":", "_").replace(".", "")
out_path = R1 / f"judge_{safe}.jsonl"
done: set[str] = set()
if out_path.exists():
    for ln in out_path.read_text(encoding="utf-8").splitlines():
        done.add(json.loads(ln)["cand_id"])
rows = [json.loads(x) for x in (R1 / inp).read_text(encoding="utf-8").splitlines() if x.strip()]
todo = [r for r in rows if r["cand_id"] not in done]
print(model, "todo", len(todo), "of", len(rows), "prompt_sha", PROMPT_SHA, flush=True)
t_all = time.time()
for i, r in enumerate(todo):
    body = {"model": model, "stream": False, "keep_alive": "20m", "format": SCHEMA,
            "options": {"temperature": 0, "seed": 42, "num_predict": 200, "num_ctx": 2048},
            "messages": [{"role": "system", "content": sys_part},
                         {"role": "user", "content": user_tpl.replace("{query}", r["query"])}]}
    t0 = time.time()
    res, err = None, None
    for attempt in range(1, 4):
        try:
            res = json.loads(post("/api/chat", body, timeout=600)["message"]["content"])
            err = None
            break
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"cand_id": r["cand_id"], "model": model, "judge": res, "error": err,
                            "seconds": round(time.time() - t0, 2), "prompt_sha": PROMPT_SHA,
                            "ts": datetime.now(timezone.utc).isoformat()}, ensure_ascii=False) + "\n")
    if i % 25 == 0:
        print(i, len(todo), round(time.time() - t_all), "s elapsed", err, flush=True)
print("DONE", model, round(time.time() - t_all), flush=True)
