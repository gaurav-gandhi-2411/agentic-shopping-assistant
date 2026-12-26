from __future__ import annotations

import hashlib
import json
import random
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import GENERATORS, TARGETS, parse_cli  # noqa: E402
from consensus import FIELDS, JUDGES, NC  # noqa: E402

R1, _ = parse_cli("R1 build report and gen_config.json")
IN = R1 / "in"


def jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


final = jl(R1 / "final_300.jsonl")
dev, held = jl(R1 / "dev_120.jsonl"), jl(R1 / "heldout_180.jsonl")
reps, swaps = jl(R1 / "replacements_log.jsonl"), jl(R1 / "swaps_log.jsonl")
jst = json.loads((R1 / "judge_stats.json").read_text(encoding="utf-8"))
ded = json.loads((R1 / "dedupe_result_topup2.json").read_text(encoding="utf-8"))
man = json.loads((R1 / "split_manifest.json").read_text(encoding="utf-8"))
old_cfg = json.loads((IN / "gen_config_r1.json").read_text(encoding="utf-8"))
n = len(final)
GEN = ["women", "men", "kids", "mixed", "unspecified"]
pct = lambda a, b: f"{100 * a / b:.1f}%"  # noqa: E731


def gcounts(key: str) -> Counter:
    if key == "consensus":
        return Counter(q["judge_consensus"]["gender"] for q in final)
    if key == "heuristic":
        return Counter(q["heuristic"]["gender"] for q in final)
    return Counter(q["generator_label"]["gender"] for q in final)


def accept(c: Counter) -> dict:
    sp = sum(c[k] for k in ("women", "men", "kids", "mixed"))
    return {"n_specified": sp, "women": c["women"] / sp, "men": c["men"] / sp, "kids_mixed": (c["kids"] + c["mixed"]) / sp}


cc = gcounts("consensus")
A = accept(cc)
hi = sum(1 for q in final if q["judge_consensus"]["hinglish"] is True)
bu = sum(1 for q in final if q["judge_consensus"]["has_budget"] is True)
bad = sum(1 for q in final if q["judge_consensus"]["validity"] == "incoherent")
strata_ok = all(sum(1 for q in final if q["stratum"] == s) == t for s, t in TARGETS.items())
rows = [
    ("women share of gender-specified", f"{100 * A['women']:.1f}% (n={cc['women']}/{A['n_specified']})", "45% +/- 2 pp (43.0-47.0)", abs(A["women"] - 0.45) <= 0.02 + 1e-9),
    ("men share", f"{100 * A['men']:.1f}% (n={cc['men']}/{A['n_specified']})", "40% +/- 3 pp (37.0-43.0)", abs(A["men"] - 0.40) <= 0.03 + 1e-9),
    ("kids+mixed share", f"{100 * A['kids_mixed']:.1f}% (n={cc['kids'] + cc['mixed']}/{A['n_specified']})", "15% +/- 3 pp (12.0-18.0)", abs(A["kids_mixed"] - 0.15) <= 0.03 + 1e-9),
    ("8 strata exactly on target", ", ".join(f"{s}={sum(1 for q in final if q['stratum'] == s)}/{t}" for s, t in TARGETS.items()), "exact", strata_ok),
    ("Hinglish (consensus)", f"{hi}/{n} = {pct(hi, n)}", ">= 30%", hi / n >= 0.30),
    ("explicit budget (consensus has_budget)", f"{bu}/{n} = {pct(bu, n)}", ">= 25%", bu / n >= 0.25),
    ("consensus-incoherent items in final 300", str(bad), "0", bad == 0),
]
L: list[str] = []
L.append("# R1 v2 realistic shopper set (judge-consensus rebuild)\n")
L.append("All local (Ollama, 127.0.0.1), $0, no network beyond localhost. Inputs read from r1/ (read-only); everything written to r1v2/.\n")
L.append("## 1. The recorded miss (r1, before this rebuild)\n")
L.append("r1/summary.md reported, on HEURISTIC tags, women 35.1% / men 46.0% / kids+mixed 18.8% among gender-specified (target 45/40/15) and marked it "
         "within a self-invented +/-10 pp tolerance; that was wrong (women -9.9 pp). The heuristic tagger agreed with the generator's own gender label on only 194/300 "
         "(e.g. 'girl' mapped to kids). Re-measured with the 3-judge consensus used here, the ORIGINAL 300 look like:\n")
o = jst["original300_consensus"]
L.append(f"- original 300, judge consensus gender counts {o['gender_counts']}: women {100 * o['women']:.1f}%, men {100 * o['men']:.1f}%, kids+mixed {100 * o['kids_mixed']:.1f}% "
         f"of {o['n_specified']} specified; validity {o['validity']}; hinglish {o['hinglish']}; has_budget {o['has_budget']}\n")
L.append("## 2. What was done\n")
gc2 = jl(R1 / "gen_calls_topup2.jsonl")
ok2 = [c for c in gc2 if c["error"] is None]
L.append(f"1. Top-up 2 (seed 44, women-targeted): same two generators, same system prompt, same options (temperature 0.9, num_predict 2000, qwen via JSON-schema format + think:false), "
         f"batch 10, plus a WOMEN override mirroring the men override of r1/topup.py (verbatim in gen2.py / gen_config.json). Calls: {len(ok2)} successful of {len(gc2)} records "
         f"({sum(1 for c in gc2 if c['error'])} failed records: the first qwen3 call failed 3 times with HTTP 500 'CUDA error: shared object initialization failed' while the host's virtual "
         f"memory was nearly exhausted by other processes; the job was stopped by PID and restarted, all failed calls were redone, nothing else changed). {ded['raw_rows']} raw candidates "
         f"(140 per generator = 14 calls per generator: single_function 2, multi_function 2, region_community 2, budget 2, body_fit 1, colour_theme 1, family_role 2, guest_type 2; "
         f"the ~240 target was rounded up to whole calls and body_fit/colour_theme got one call because of batch granularity). Calls log: gen_calls_topup2.jsonl.")
L.append(f"2. Dedupe (exact on normalised text, then bge-m3 cosine >= 0.90 against the whole existing pool of {ded['existing_pool']} and within the new rows): "
         f"exact dropped {ded['exact_dropped']}, semantic dropped {ded['semantic_dropped_vs_existing_pool']} vs existing pool + {ded['semantic_dropped_within_new']} within the new rows; "
         f"{ded['new_candidates_kept']} new candidates kept; combined pool {ded['combined_pool']}. Log: dedupe_log_topup2.jsonl. new per stratum {ded['new_per_stratum']}, per generator {ded['new_per_generator']}.")
L.append(f"3. Validity screen: blind 3-judge screen of {jst['n_screened']} queries = the original 300 + all 250 new top-up-2 survivors + a seed-42 random reserve of 150 of the 522 remaining old-pool candidates (reduced scope: the first plan screened all 1072, but at 2-3 s/query/judge on the shared GPU that was ~4+ h, and the unscreened 372 old-pool leftovers are never eligible; llama3.1:8b had already judged 531 of the first 550 before the scope change, those verdicts are kept; screen_input700.jsonl) with qwen2.5:14b, gemma2:9b, llama3.1:8b "
         f"(sequential, one model loaded at a time), temperature 0, seed 42, JSON-schema structured output. Prompt in judge_prompt.txt "
         f"(sha256 {hashlib.sha256((R1 / 'judge_prompt.txt').read_bytes()).hexdigest()}), unchanged after the first call. Judge call failures: {jst['n_judge_failures']}. "
         f"Consensus = 2 of 3 agree, else `no_consensus`.")
L.append(f"4. Re-sample (seed 42) from the screened pool starting from the original 300 (stability): {len(reps)} consensus-incoherent items replaced (same stratum, seed-42 order) "
         f"and {len(swaps)} gender-quota swaps (out = over-represented gender group in seed-42 order, in = same stratum, under-represented group, seed-42 order). "
         f"Swap loop stopped at women 45 +/- 1 pp, men 40 +/- 1.5 pp, kids+mixed 15 +/- 1.5 pp (tighter than the registered tolerance, so the verdict has margin). "
         f"{sum(1 for q in final if q['origin'] == 'original_300')} of the 300 are original, {sum(1 for q in final if q['origin'] != 'original_300')} are new. "
         f"{sum(1 for q in final if q['topup2'])} final items come from the top-up-2 pool.")
L.append("5. Split: 120 dev / 180 held-out, see section 6.\n")
L.append("## 3. Acceptance (measure of record = judge consensus)\n")
L.append("| quota | measured | registered | verdict |\n|---|---|---|---|")
for a, b, c, d in rows:
    L.append(f"| {a} | {b} | {c} | {'PASS' if d else 'MISS'} |")
L.append(f"\n**Overall: {'ALL PASS' if all(r[3] for r in rows) else 'MISS - see rows above'}**\n")
L.append("## 4. Counts\n")
L.append("### stratum x generator (final 300)\n\n| stratum | target | final | " + " | ".join(GENERATORS) + " |\n|---|---|---|---|---|")
for s, t in TARGETS.items():
    r = [sum(1 for q in final if q["stratum"] == s and q["generator"] == g) for g in GENERATORS]
    L.append(f"| {s} | {t} | {sum(r)} | {r[0]} | {r[1]} |")
L.append("\n### Gender (final 300; counts over all 300)\n\n| label source | " + " | ".join(GEN) + " | women/men/kids+mixed among specified |\n|---|---|---|---|---|---|---|")
for name in ("consensus", "heuristic", "generator"):
    c = gcounts(name)
    a = accept(c)
    L.append(f"| {name} | " + " | ".join(str(c[k]) for k in GEN) + f" | {100 * a['women']:.1f} / {100 * a['men']:.1f} / {100 * a['kids_mixed']:.1f} (n={a['n_specified']}) |")
L.append(f"\nconsensus gender `no_consensus` count: {cc[NC]}")
hh = sum(1 for q in final if q["heuristic"]["hinglish"])
hg = sum(1 for q in final if q["generator_label"]["hinglish"])
bh = sum(1 for q in final if q["heuristic"]["has_budget"])
bg = sum(1 for q in final if q["generator_label"]["has_budget"])
L.append(f"\n### Hinglish / budget (final 300)\n\n- Hinglish: consensus {hi} ({pct(hi, n)}), heuristic {hh} ({pct(hh, n)}), generator label {hg} ({pct(hg, n)})")
L.append(f"- Explicit budget: consensus {bu} ({pct(bu, n)}), heuristic {bh} ({pct(bh, n)}), generator label {bg} ({pct(bg, n)})")
vc = Counter(q["judge_consensus"]["validity"] for q in final)
L.append(f"\n### Validity (final 300, consensus): {dict(vc)}")
vp = jst["pool_consensus_validity"]
L.append(f"### Validity (whole screened pool {jst['n_screened']}, consensus): {vp}")
cls_agree = sum(1 for q in final if q["judge_consensus"]["class"] == q["stratum"])
L.append(f"### Judge class vs intended stratum (final 300): consensus class equals intended stratum for {cls_agree}/{n} ({pct(cls_agree, n)}); "
         f"no_consensus {sum(1 for q in final if q['judge_consensus']['class'] == NC)}")
conf = Counter((q["stratum"], q["judge_consensus"]["class"]) for q in final)
L.append("\n| intended stratum | " + " | ".join(list(TARGETS) + [NC]) + " |\n|---|" + "---|" * (len(TARGETS) + 1))
for s in TARGETS:
    L.append(f"| {s} | " + " | ".join(str(conf[(s, k)]) for k in list(TARGETS) + [NC]) + " |")
L.append("\n### Judge agreement (whole screened pool, " + str(jst["n_screened"]) + " queries)\n\n| field | n | " + " | ".join(f"agree {p}" for p in ["qwen2.5:14b|gemma2:9b", "qwen2.5:14b|llama3.1:8b", "gemma2:9b|llama3.1:8b"])
         + " | all 3 agree | Fleiss kappa | no_consensus |\n|---|---|---|---|---|---|---|---|")
for f in FIELDS:
    a = jst["agreement_all_screened"][f]
    pw = a["pairwise_agreement"]
    L.append(f"| {f} | {a['n_items']} | " + " | ".join(f"{100 * pw[k]:.1f}%" for k in ["qwen2.5:14b|gemma2:9b", "qwen2.5:14b|llama3.1:8b", "gemma2:9b|llama3.1:8b"])
             + f" | {100 * a['all_three_agree']:.1f}% | {a['fleiss_kappa']} | {a['no_consensus']} |")
L.append("\nSame table restricted to the original 300 is in judge_stats.json (agreement_original_300).")
L.append("\n## 5. Replacements and swaps\n")
L.append(f"### Replacements of consensus-incoherent items ({len(reps)})\n")
L.append("| slot | out | in | stratum | out query | in query |\n|---|---|---|---|---|---|")
for r in reps:
    L.append(f"| {r['slot']} | {r['out']} | {r['in']} | {r['stratum']} | {r['out_query']} | {r['in_query']} |")
L.append(f"\n### Gender-quota swaps ({len(swaps)})\n")
L.append("| slot | out | in | stratum | out (consensus gender) | in (consensus gender) | reason |\n|---|---|---|---|---|---|---|")
for r in swaps:
    L.append(f"| {r['slot']} | {r['out']} | {r['in']} | {r['stratum']} | {r['out_query']} ({r['out_consensus_gender']}) | {r['in_query']} ({r['in_consensus_gender']}) | {r['reason']} |")
L.append("\n## 6. Split (120 dev / 180 held-out)\n")
L.append(f"seed {man['seed']}; {man['method']}\n\nid scheme: {man['id_scheme']}\n")
L.append("| stratum | gender group | language | total | dev | held-out |\n|---|---|---|---|---|---|")
for c in man["cells"]:
    L.append(f"| {c['stratum']} | {c['gender_group']} | {c['language']} | {c['total']} | {c['dev']} | {c['heldout']} |")
L.append("\n| stratum | dev | held-out |\n|---|---|---|")
for s in TARGETS:
    L.append(f"| {s} | {sum(1 for q in dev if q['stratum'] == s)} | {sum(1 for q in held if q['stratum'] == s)} |")
L.append(f"| total | {len(dev)} | {len(held)} |")
L.append("\nFiles (sha256):\n")
for fn in ("dev_120.jsonl", "heldout_180.jsonl", "final_300.jsonl", "split_manifest.json", "judge_prompt.txt"):
    L.append(f"- `{fn}` `{hashlib.sha256((R1 / fn).read_bytes()).hexdigest()}`")
rng = random.Random(7)
for title, S in (("dev", dev), ("held-out", held)):
    L.append(f"\n## 7. 5 random examples per stratum: {title}\n")
    for s in TARGETS:
        pool_s = [q for q in S if q["stratum"] == s]
        ex = rng.sample(pool_s, min(5, len(pool_s)))
        L.append(f"### {s}\n" + "\n".join(f"- `{q['id']}` ({q['generator'].split(':')[0]}; {q['judge_consensus']['gender']}; "
                                            f"{'hinglish' if q['judge_consensus']['hinglish'] is True else 'english'}) {q['query']}" for q in ex) + "\n")
L.append("## 8. Notes, deviations and caveats\n")
L.append("- Cause of the recorded miss: the HEURISTIC tagger, not the sample. Under judge consensus the ORIGINAL 300 were already women 50.7% / men 38.2% / kids+mixed 11.1% "
         "(women +5.7 pp over, kids+mixed 3.9 pp under). The women-targeted top-up was therefore mostly not needed for the gender quota: only "
         f"{sum(1 for q in final if q['topup2'])} top-up-2 item entered the final 300; the {len(swaps)} swaps mostly moved women -> kids+mixed/men, drawing on the existing pool.")
L.append("- Validity: 7/700 valid_oos and 0 incoherent by consensus, so the incoherent-replacement rule never fired. Fleiss kappa for validity (0.30) is low only because of "
         "class imbalance (kappa paradox; raw pairwise agreement 98-99%); do not read it as unreliable judging.")
L.append("- Judge `class` is weak: all three judges over-assign single_function; consensus class equals the intended stratum for only 33.7% of the final 300 and Fleiss kappa is 0.33. "
         "Per the plan the intended (generation) stratum is the stratum of record and class is reported alongside; it must not be used to re-stratify.")
L.append("- Gender (kappa 0.80), hinglish (0.68), has_budget (0.99), budget_inr (1.00) judge agreement is acceptable-to-high; hinglish is the noisiest quota field "
         "(consensus 34.3% vs generator label 43.3% vs heuristic 40.0%) - the >=30% quota passes by 4.3 pp on the stricter measure.")
L.append("- Screen scope reduced from 1072 to 700 (see section 2 item 3); the 372 unscreened old-pool candidates were never eligible. Note the registered rule 'keep as many of the original 300 as possible' held: 289/300 retained.")
L.append("- Infrastructure incidents (no effect on results): (a) first qwen3:30b-a3b calls of top-up 2 failed with HTTP 500 CUDA 'shared object initialization failed' while host virtual memory was exhausted; restarted, resumed, redone; "
         "(b) `localhost` resolved IPv6-first and added ~1.7 s per call; client switched to 127.0.0.1 mid-screen (same server, same requests otherwise; the judge prompt/options were unchanged, sha256 above); "
         "(c) llama3.1:8b judge job was stopped and resumed three times by PID (resumable, results appended per query).")
L.append("- Judge verdicts are deterministic per (model, prompt, query) at temperature 0 / seed 42, but GPU kernels are not guaranteed bit-identical across runs; re-running may flip a handful of borderline items. The committed judge_*.jsonl files are the record.")
(R1 / "summary.md").write_text("\n".join(L), encoding="utf-8")

# gen_config.json: r1 config + top-up-2 seed and judge config
tags = json.loads(urllib.request.urlopen(common.OLLAMA + "/api/tags").read().decode())["models"]  # noqa: S310
digests = {m["name"]: m["digest"] for m in tags if m["name"] in GENERATORS + JUDGES + ["bge-m3:latest"]}
cfg = dict(old_cfg)
cfg["options"] = {**old_cfg["options"], "seed_topup2": 44}
cfg["ollama_digests"] = {**old_cfg["ollama_digests"], **digests}
src = (common.BUILD_DIR / "gen2.py").read_text(encoding="utf-8")
ns: dict = {}
exec(src[src.index("WOMEN = ("): src.index("seed = 44")], ns)  # noqa: S102 - own file, literal only
cfg["topup2"] = {"seed": 44, "focus": "women", "women_override_verbatim": ns["WOMEN"], "calls_per_stratum_per_generator":
                 {"single_function": 2, "multi_function": 2, "region_community": 2, "budget": 2, "body_fit": 1, "colour_theme": 1, "family_role": 2, "guest_type": 2},
                 "raw_rows": ded["raw_rows"], "call_idx_base": 200, "calls_log": "gen_calls_topup2.jsonl",
                 "dedupe": {k: ded[k] for k in ("exact_dropped", "semantic_dropped_vs_existing_pool", "semantic_dropped_within_new", "new_candidates_kept", "combined_pool")}}
cfg["judges"] = {"models": JUDGES, "temperature": 0, "seed": 42, "num_predict": 200, "num_ctx": 2048, "format": "json schema (judge.py SCHEMA)",
                 "blind": "only the query text is sent; no generator, stratum or intended tags", "consensus": "2 of 3 agree per field, else no_consensus",
                 "prompt_file": "judge_prompt.txt", "prompt_sha256": hashlib.sha256((R1 / "judge_prompt.txt").read_bytes()).hexdigest(),
                 "screened_pool_size": jst["n_screened"], "endpoint_note": "127.0.0.1:11434 (localhost resolved IPv6-first and added ~1.7 s per call; same server)"}
cfg["split"] = {"seed": 42, "dev": 120, "heldout": 180}
cfg["written_ts_epoch"] = int(time.time())
(R1 / "gen_config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")
print("\n".join(L[:40]))
