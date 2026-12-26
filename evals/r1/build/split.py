from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TARGETS, parse_cli  # noqa: E402

# Pre-registered split: 120 dev / 180 held-out, stratified by stratum x consensus gender group x consensus Hinglish,
# seed 42, largest-remainder allocation per cell with the per-stratum dev total fixed at 40% of the stratum target.
R1, _ = parse_cli("R1 pre-registered 120/180 split (seed 42)")
SEED = 42
DEV_PER_STRATUM = {"single_function": 18, "multi_function": 16, "region_community": 16, "budget": 16, "body_fit": 12,
                   "colour_theme": 12, "family_role": 14, "guest_type": 16}
assert sum(DEV_PER_STRATUM.values()) == 120
assert all(DEV_PER_STRATUM[s] * 5 == TARGETS[s] * 2 for s in TARGETS)  # exactly 40% of each stratum target

final = [json.loads(x) for x in (R1 / "final_300.jsonl").read_text(encoding="utf-8").splitlines()]


def gcell(q: dict) -> str:
    g = q["judge_consensus"]["gender"]
    return {"women": "women", "men": "men", "kids": "kids+mixed", "mixed": "kids+mixed"}.get(g, "unspecified/no_consensus")


def cell(q: dict) -> tuple[str, str, str]:
    return (q["stratum"], gcell(q), "hinglish" if q["judge_consensus"]["hinglish"] is True else "english")


rng = random.Random(SEED)
cells: dict[tuple, list[dict]] = {}
for q in sorted(final, key=lambda x: x["cand_id"]):
    cells.setdefault(cell(q), []).append(q)
alloc: dict[tuple, int] = {}
for s in TARGETS:
    cs = sorted(k for k in cells if k[0] == s)
    ideal = {k: 0.4 * len(cells[k]) for k in cs}
    base = {k: min(math.floor(ideal[k] + 1e-9), len(cells[k])) for k in cs}
    rest = DEV_PER_STRATUM[s] - sum(base.values())
    ties = {k: rng.random() for k in cs}  # seeded tie-break
    ranked = sorted(cs, key=lambda k: (-(ideal[k] - base[k]), ties[k]))
    while rest > 0:
        for k in ranked:
            if rest > 0 and base[k] < len(cells[k]):
                base[k] += 1
                rest -= 1
    alloc.update(base)
dev_ids: set[str] = set()
for k in sorted(cells):
    members = list(cells[k])
    rng.shuffle(members)
    dev_ids.update(m["id"] for m in members[: alloc[k]])
dev = sorted((q for q in final if q["id"] in dev_ids), key=lambda q: q["id"])
held = sorted((q for q in final if q["id"] not in dev_ids), key=lambda q: q["id"])
assert len(dev) == 120 and len(held) == 180, (len(dev), len(held))


def write(name: str, rows: list[dict], split: str) -> str:
    text = "\n".join(json.dumps({**r, "split": split}, ensure_ascii=False) for r in rows) + "\n"
    (R1 / name).write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


sha_dev = write("dev_120.jsonl", dev, "dev")
sha_held = write("heldout_180.jsonl", held, "heldout")
table = [{"stratum": k[0], "gender_group": k[1], "language": k[2], "total": len(cells[k]), "dev": alloc[k], "heldout": len(cells[k]) - alloc[k]}
         for k in sorted(cells)]
man = {"seed": SEED, "method": "stratified split; cell = stratum x consensus gender group (women/men/kids+mixed/unspecified-or-no_consensus) x consensus Hinglish; "
       "per-stratum dev total fixed at 40% of the stratum target; within a stratum dev slots allocated to cells by largest remainder of 0.4*cell size "
       "(ties broken by seeded rng, capped at cell size); members of each cell drawn by random.Random(42) shuffle over cand_id-sorted cell lists, cells processed in sorted order.",
       "id_scheme": "ids r1-001..r1-300: a retained original query keeps its original r1 id; a replacement/swapped-in query takes the id of the slot it replaced (see replacements_log.jsonl, swaps_log.jsonl).",
       "dev_per_stratum": DEV_PER_STRATUM, "n_dev": len(dev), "n_heldout": len(held), "cells": table,
       "files": {"dev_120.jsonl": {"sha256": sha_dev, "n": len(dev)}, "heldout_180.jsonl": {"sha256": sha_held, "n": len(held)}},
       "ids_dev": [q["id"] for q in dev]}
# The pinned manifest has CRLF line endings; set them so every platform matches.
(R1 / "split_manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8", newline="\r\n")
print(json.dumps({"dev": len(dev), "heldout": len(held), "sha_dev": sha_dev, "sha_held": sha_held,
                  "dev_per_stratum": {s: sum(1 for q in dev if q["stratum"] == s) for s in TARGETS}}, indent=1))
