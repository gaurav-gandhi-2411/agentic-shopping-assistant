from __future__ import annotations

import json
import random
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import GENERATORS, SYSTEM, TARGETS, build_prompt, parse_cli  # noqa: E402

common.OLLAMA = common.OLLAMA_LOCALHOST  # the first pass used localhost

R1, ARGS = parse_cli("R1 first-pass config and summary: [suffix]")
SUF = ARGS[0] if ARGS else "_after_topup"
for a, b in [(f"queries{SUF}.jsonl", "queries.jsonl"), (f"dedupe_log{SUF}.jsonl", "dedupe_log.jsonl"),
             (f"process_result{SUF}.json", "process_result_final.json")]:
    if SUF:
        shutil.copy(R1 / a, R1 / b)

tags = json.loads(urllib.request.urlopen(common.OLLAMA + "/api/tags").read().decode())["models"]  # noqa: S310
digests = {m["name"]: m["digest"] for m in tags if m["name"] in GENERATORS + ["bge-m3:latest"]}


def calls(fn: str) -> list[dict]:
    p = R1 / fn
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


allc = calls("gen_calls.jsonl")
topc = calls("gen_calls_topup.jsonl")
ts = [c["ts"] for c in allc + topc]
cfg = {
    "generators": GENERATORS, "options": {"temperature": 0.9, "seed_main": 42, "seed_topup": 43, "num_predict": 2000},
    "qwen_notes": "think:false sent but this build leaked reasoning into content (hit num_predict, 3 failed attempts); "
                  "final qwen calls use ollama structured output (format=JSON schema, top-level array) + think:false. llama calls: free-text JSON array, parsed robustly.",
    "retry": "malformed batch retried at most twice (seed+attempt on retry)", "batch_size": 10,
    "raw_per_generator_target": common.RAW_PER_GEN, "stratum_targets": TARGETS,
    "raw_per_stratum_per_generator": {s: max(10, round(common.RAW_PER_GEN * t / sum(TARGETS.values()))) for s, t in TARGETS.items()},
    "embedding": {"model": "bge-m3:latest", "endpoint": "/api/embed", "cosine_threshold": 0.90},
    "system_prompt": SYSTEM, "stratum_descriptions": common.STRATUM_DESC, "functions_rotation": common.FUNCTIONS,
    "length_rotation": common.LENGTHS,
    "example_user_prompts_call0": {s: build_prompt(s, 10, 0, True) for s in TARGETS},
    "qwen_json_schema": common.SCHEMA,
    "topup_focus_overrides_verbatim": None,
    "ollama_digests": digests, "first_call_ts": min(ts), "last_call_ts": max(ts),
    "n_calls_main": len(allc), "n_calls_topup": len(topc),
}
src = (common.BUILD_DIR / "topup.py").read_text(encoding="utf-8")
ns: dict = {}
start = src.index("FOCUS = {")
end = src.index("seed = 43")
exec(src[start:end], ns)  # noqa: S102 - own file, dict literal only
cfg["topup_focus_overrides_verbatim"] = ns["FOCUS"]
(R1 / "gen_config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")

# summary
Q = [json.loads(x) for x in (R1 / "queries.jsonl").read_text(encoding="utf-8").splitlines()]
res = json.loads((R1 / ("process_result_final.json" if SUF else "process_result.json")).read_text())
first = json.loads((R1 / "process_result_first_pass.json").read_text())
n = len(Q)
L = [f"# R1 realistic shopper set summary\n\nFinal n = {n}. Generated locally on Ollama only.\n"]
L.append("## Counts: stratum x generator\n\n| stratum | target | final | " + " | ".join(GENERATORS) + " |\n|---|---|---|---|---|")
for s, t in TARGETS.items():
    row = [sum(1 for q in Q if q["stratum"] == s and q["generator"] == g) for g in GENERATORS]
    L.append(f"| {s} | {t} | {sum(row)} | {row[0]} | {row[1]} |")
hi = sum(q["hinglish"] for q in Q)
bu = sum(q["has_budget"] for q in Q)
gc = {g: sum(1 for q in Q if q["gender"] == g) for g in ["women", "men", "kids", "mixed", "unspecified"]}
L.append(f"\n## Cross-cutting quotas (heuristic tags)\n\n- Hinglish: {hi}/{n} = {100 * hi / n:.1f}% (quota >= 30%)\n- Explicit INR budget: {bu}/{n} = {100 * bu / n:.1f}% (quota >= 25%)")
L.append(f"- Gender counts (heuristic): {gc}; share of all {n}: " + ", ".join(f"{k} {100 * v / n:.1f}%" for k, v in gc.items()))
sp = n - gc["unspecified"]
L.append(f"- Among gender-specified ({sp}): women {100 * gc['women'] / sp:.1f}%, men {100 * gc['men'] / sp:.1f}%, kids+mixed {100 * (gc['kids'] + gc['mixed']) / sp:.1f}% (target 45/40/15)")
L.append(f"- Quota verdicts (json): `{json.dumps({k: v['pass'] for k, v in res['quotas'].items()})}`")
L.append(f"\n## Dedupe\n\nFinal pass (main + top-up pools): raw rows {res['n_rows']}, exact dropped {res['n_exact_dropped']}, semantic (cos>=0.90) dropped {res['n_semantic_dropped']} "
         f"(within-generator {res['n_semantic_within_generator']}, across {res['n_semantic_across_generator']}), pool {res['pool_size']}.\n"
         f"First pass (main only): raw {first['n_rows']}, exact {first['n_exact_dropped']}, semantic {first['n_semantic_dropped']} "
         f"(within {first['n_semantic_within_generator']}, across {first['n_semantic_across_generator']}), pool {first['pool_size']}. First-pass quotas: "
         f"`{json.dumps({k: (v['pass'], v['value']) for k, v in first['quotas'].items()})}`")
L.append(f"\nShortfalls: {res['shortfall'] or 'none'}")
rng = random.Random(7)
L.append("\n## 10 random examples per stratum\n")
for s in TARGETS:
    ex = rng.sample([q for q in Q if q["stratum"] == s], 10)
    L.append(f"### {s}\n" + "\n".join(f"- `{q['id']}` ({q['generator'].split(':')[0]}) {q['query']}" for q in ex) + "\n")
(R1 / "summary.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L[:20]))
