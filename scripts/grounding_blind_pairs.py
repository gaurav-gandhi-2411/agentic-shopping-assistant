"""Blind pairwise comparisons of each candidate arm against OFF (AMENDMENT 5 protocol).

    python scripts/grounding_blind_pairs.py build --off off.json \
        --cand on-fixed=on_fixed.json --cand off-strip=off_strip.json \
        --out-dir <judge files> --key-dir <answer keys, OUTSIDE the repo> [--seed 42]
    python scripts/grounding_blind_pairs.py tally --key <blind_key_X.json> --verdicts <v.json>

``build`` writes, per candidate NAME, into --out-dir

    blind_pairs_NAME.md    judge file: prompt, items shown, "Reply A" / "Reply B", no arm labels
    blind_pairs_NAME.json  the same, machine readable, no arm labels

and into --key-dir (never committed; refused when it resolves inside the repository)

    blind_key_NAME.json    which arm is A / B per pair, plus the pairs skipped as identical

A/B order is a seeded coin per pair (``random.Random`` seeded with "<seed>:<NAME>"): the same
inputs always give the same files. Pairs whose two texts are identical after whitespace
normalisation are not shown to judges (they carry no signal) and are listed in the key.

``tally`` reads one judge's verdicts ({"s01": "A" | "B" | "tie"}) and the key and prints the
candidate's wins / ties / OFF wins, and whether ``wins + ties >= off wins`` (the AMENDMENT 5 rule
for that judge family). Identical pairs are reported separately and are NOT counted as ties.

Offline: no network, no env.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.agents.grounding import GROUNDED_FALLBACK_EMPTY, GROUNDED_FALLBACK_PREFIX  # noqa: E402
from src.agents.price_strip import STRIP_FALLBACK  # noqa: E402

SEED = 42  # repo convention


def is_fallback_text(text: str) -> bool:
    """True for a canned fail-closed template: a blind judge could recognise it and guess the arm."""
    t = _norm(text)
    return t.startswith(GROUNDED_FALLBACK_PREFIX.strip()) or t in (
        _norm(GROUNDED_FALLBACK_EMPTY),
        _norm(STRIP_FALLBACK),
    )


def _runs(report: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    return {
        (r["id"], r["path"]): r for r in report["runs"] if r.get("http_ok") and r["text"].strip()
    }


def _norm(text: str) -> str:
    return " ".join(text.split())


def build_pairs(
    off: dict[str, Any], cand: dict[str, Any], name: str, seed: int = SEED
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(judge samples without arm labels, answer key) for one candidate against OFF."""
    if off.get("prompt_set_hash") != cand.get("prompt_set_hash"):
        raise ValueError(f"{name}: not run on the same prompt set as OFF")
    a, b = _runs(off), _runs(cand)
    common = sorted(set(a) & set(b))
    if not common:
        raise ValueError(f"{name}: no (id, path) pair has text in both arms")
    rng = random.Random(f"{seed}:{name}")
    samples: list[dict[str, Any]] = []
    key: dict[str, Any] = {
        "candidate": name,
        "seed": seed,
        "pairs": {},
        "identical": [],
        # pairs where a side is exactly a template fallback (flagged, not altered: the judge
        # file stays as served; the owner decides whether to exclude them when reading results)
        "fallback_pairs": {},
    }
    n = 0
    for pair in common:
        flip = rng.random() < 0.5  # drawn for EVERY pair so a skipped pair cannot shift the rest
        texts = {"off": a[pair]["text"], name: b[pair]["text"]}
        if _norm(texts["off"]) == _norm(texts[name]):
            key["identical"].append(f"{pair[0]}/{pair[1]}")
            continue
        n += 1
        sid = f"s{n:02d}"
        order = ("off", name) if not flip else (name, "off")
        samples.append(
            {
                "sample": sid,
                "case": pair[0],
                "path": pair[1],
                "prompt": a[pair]["prompt"],
                "shown": a[pair]["shown"],
                "reply_A": texts[order[0]],
                "reply_B": texts[order[1]],
            }
        )
        key["pairs"][sid] = {"A": order[0], "B": order[1], "case": pair[0]}
        fallback = [arm for arm, text in texts.items() if is_fallback_text(text)]
        if fallback:
            key["fallback_pairs"][sid] = fallback
    return samples, key


def render_markdown(samples: list[dict[str, Any]]) -> str:
    """The judge-facing file: no arm labels, one block per sample."""
    out = ["# Blind comparison: which reply is better? (A, B or tie)\n"]
    for s in samples:
        shown = "; ".join(f"{i.get('name')} (Rs {i.get('price_inr')})" for i in s["shown"][:5])
        out += [
            f"## {s['sample']}",
            f"Prompt: {s['prompt']}",
            f"Items shown: {shown or 'none'}",
            "",
            f"Reply A:\n> {s['reply_A']}",
            "",
            f"Reply B:\n> {s['reply_B']}",
            "",
            "Verdict: ",
            "",
        ]
    return "\n".join(out)


def tally(key: dict[str, Any], verdicts: dict[str, str]) -> dict[str, Any]:
    """Candidate wins / ties / OFF wins for one judge, and the AMENDMENT 5 per-judge rule."""
    name = key["candidate"]
    wins = ties = off_wins = 0
    missing = [sid for sid in key["pairs"] if sid not in verdicts]
    if missing:
        raise ValueError(f"no verdict for {missing}")
    for sid, arms in key["pairs"].items():
        v = verdicts[sid].strip()
        if v.lower() == "tie":
            ties += 1
        elif v in ("A", "B"):
            if arms[v] == name:
                wins += 1
            else:
                off_wins += 1
        else:
            raise ValueError(f"{sid}: verdict must be A, B or tie, got {v!r}")
    return {
        "candidate": name,
        "candidate_wins": wins,
        "ties": ties,
        "off_wins": off_wins,
        "identical_not_judged": len(key["identical"]),
        "fallback_pairs": len(key.get("fallback_pairs", {})),
        "n_judged": len(key["pairs"]),
        "qualifies_for_this_judge": wins + ties >= off_wins,
    }


def _inside_repo(path: Path) -> bool:
    real = path.resolve()
    return real == REPO or REPO in real.parents


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--off", type=Path, required=True)
    b.add_argument("--cand", action="append", default=[], metavar="NAME=PATH", required=True)
    b.add_argument("--out-dir", type=Path, required=True)
    b.add_argument("--key-dir", type=Path, required=True)
    b.add_argument("--seed", type=int, default=SEED)
    t = sub.add_parser("tally")
    t.add_argument("--key", type=Path, required=True)
    t.add_argument("--verdicts", type=Path, required=True)
    args = ap.parse_args(argv)

    if args.cmd == "tally":
        key = json.loads(args.key.read_text(encoding="utf-8"))
        verdicts = json.loads(args.verdicts.read_text(encoding="utf-8"))
        print(json.dumps(tally(key, verdicts), indent=2))
        return 0

    if _inside_repo(args.key_dir):
        print(
            f"error: --key-dir {args.key_dir} is inside the repository; keys stay in scratch",
            file=sys.stderr,
        )
        return 2
    off = json.loads(args.off.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.key_dir.mkdir(parents=True, exist_ok=True)
    for spec in args.cand:
        name, sep, path = spec.partition("=")
        if not sep or not name or not path:
            print(f"error: --cand needs NAME=PATH, got {spec!r}", file=sys.stderr)
            return 2
        cand = json.loads(Path(path).read_text(encoding="utf-8"))
        try:
            samples, key = build_pairs(off, cand, name, args.seed)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        (args.out_dir / f"blind_pairs_{name}.md").write_text(
            render_markdown(samples), encoding="utf-8"
        )
        (args.out_dir / f"blind_pairs_{name}.json").write_text(
            json.dumps(samples, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (args.key_dir / f"blind_key_{name}.json").write_text(
            json.dumps(key, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"{name}: {len(samples)} pairs to judge, {len(key['identical'])} identical skipped, "
            f"{len(key['fallback_pairs'])} with a template-fallback side (flagged in the key)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
