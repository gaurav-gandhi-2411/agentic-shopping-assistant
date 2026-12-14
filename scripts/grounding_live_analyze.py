"""Analyse a pair of live grounding reports (ON / OFF) for docs/grounding-live-eval-*.md.

    python scripts/grounding_live_analyze.py --on <on.json> --off <off.json> --out <metrics.json>

Reports come from ``python -m evals.grounding.run --llm groq --agent real --prompts-file ...``.
Offline and read-only: no network, no index, no env. Computes

  (a) ID-format compliance of the ON arm's RAW replies: a reply is *compliant* when it carries at
      least one ``[item:ID]`` / ``[price:ID]`` token, every such token is well formed with an id
      that belongs to an item shown that turn, and no price is typed as a bare number;
  (b) survivors: numbers in the FINAL text (digits and number words) that match no shown card
      price, id, name number, number the shopper typed, or code-computed total; plus the
      claim checker's own violations on that text;
  (d) tokens per turn and per arm, and median latency (pacing sleep already excluded).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.agents.claim_checker import _normalize_number_words, check  # noqa: E402

_BRACKET = re.compile(r"\[[^\]\n]{0,100}\]")
_GOOD = re.compile(r"^\[(?P<kind>item|price):(?P<id>[A-Za-z0-9_-]+)\]$")
_PRICEISH = re.compile(r"\[\s*(?:item|price)\s*:", re.IGNORECASE)
_BARE_PRICE = re.compile(
    r"(?:₹|\brs\.?|\binr)\s*\d[\d,]*|\b\d[\d,]*\s*(?:rupees|/-)", re.IGNORECASE
)
_NUM = re.compile(r"(?<![\w-])\d[\d,]*(?:\.\d+)?")


def raw_compliance(raw: str, shown_ids: set[str], prompt: str = "") -> dict[str, Any]:
    """Token-level breakdown of one raw reply.

    A bare price equal to a number the shopper typed (budget echo, "under 1500") is not a
    catalogue price claim and does not break compliance.
    """
    good = bad = invalid_id = 0
    for tok in _BRACKET.findall(raw):
        if not _PRICEISH.match(tok):
            continue
        m = _GOOD.match(tok)
        if not m:
            bad += 1
        elif m.group("id") not in shown_ids:
            invalid_id += 1
        else:
            good += 1
    stripped = _BRACKET.sub(" ", raw)
    typed = {_val(n) for n in _NUM.findall(_normalize_number_words(prompt))}
    bare = [
        b
        for b in _BARE_PRICE.findall(stripped)
        if not any(abs(_val(n) - t) <= 0.5 for n in _NUM.findall(b) for t in typed)
    ]
    compliant = good > 0 and bad == 0 and invalid_id == 0 and not bare
    return {
        "good": good,
        "malformed": bad,
        "invalid_id": invalid_id,
        "bare_prices": bare,
        "compliant": compliant,
    }


def _val(s: str) -> float:
    return float(s.replace(",", ""))


def untraced_numbers(run: dict[str, Any]) -> list[dict[str, str]]:
    """Numbers (digits or number words) in the final text that trace to nothing shown."""
    shown = run["shown"]
    allowed: set[float] = set()
    for it in shown:
        if it.get("price_inr") is not None:
            allowed.add(float(it["price_inr"]))
        for src in (str(it.get("id") or ""), str(it.get("name") or "")):
            allowed.update(_val(n) for n in _NUM.findall(src))
    allowed.update(_val(n) for n in _NUM.findall(_normalize_number_words(run["prompt"])))
    text = _normalize_number_words(run["text"])
    out = []
    for m in _NUM.finditer(text):
        v = _val(m.group(0))
        if any(abs(v - a) <= 0.5 for a in allowed):
            continue
        # "Pick one", "One-Piece Dress": the claim checker's word-number pass reads the pronoun
        # or a name word as 1; that is not a claim.
        word = next(
            (w for w in re.finditer(r"[A-Za-z]+", run["text"]) if w.start() <= m.start() < w.end()),
            None,
        )
        if word and word.group(0).lower() in {"one", "a", "an"}:
            continue
        lo = max(0, m.start() - 50)
        out.append({"number": m.group(0), "context": run["text"][lo : m.end() + 50]})
    return out


def checker_commit() -> str:
    """SHA of the last commit that touched the claim checker, '+dirty' if the file differs.

    AMENDMENT 6: the rule version used to score a run is recorded with the numbers. This is the
    checker the analysis ran with; the live report carries the commit of the run itself.
    """
    path = "src/agents/claim_checker.py"

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=False
        ).stdout.strip()

    sha = git("log", "-1", "--format=%H", "--", path) or "unknown"
    return sha + ("+dirty" if git("status", "--porcelain", "--", path) else "")


def analyse_arm(report: dict[str, Any]) -> dict[str, Any]:
    """Per-arm metrics from one report."""
    turns = []
    for r in report["runs"]:
        shown_ids = {str(i["id"]) for i in r["shown"] if i.get("id") is not None}
        comps = [raw_compliance(x, shown_ids, r["prompt"]) for x in r["raw"]]
        calls = [e for e in r["llm_events"] if e.get("event") == "llm_call"]
        items = [
            {"article_id": i["id"], "display_name": i["name"], "price_inr": i["price_inr"]}
            for i in r["shown"]
        ]
        viol = check(r["text"], items, user_text=r["prompt"])
        turns.append(
            {
                "id": r["id"],
                "prompt": r["prompt"],
                "n_raw": len(r["raw"]),
                "compliance": comps,
                "untraced": untraced_numbers(r),
                "checker_violations": [
                    {"kind": v.kind, "text": v.text, "reason": v.reason} for v in viol
                ],
                "llm_calls": len(calls),
                "tokens_in": sum(e.get("input_tokens") or 0 for e in calls),
                "tokens_out": sum(e.get("output_tokens") or 0 for e in calls),
                "latency_s": r["latency_s"],
                "text": r["text"],
            }
        )
    lat = [t["latency_s"] for t in turns]
    comp_all = [c for t in turns for c in t["compliance"]]
    return {
        "grounded_rendering": report.get("grounded_rendering"),
        "commit": report.get("commit"),
        "status": report.get("status"),
        "n_turns": len(turns),
        "n_raw_replies": len(comp_all),
        "compliant_replies": sum(c["compliant"] for c in comp_all),
        "replies_with_malformed_token": sum(c["malformed"] > 0 for c in comp_all),
        "replies_with_invalid_id": sum(c["invalid_id"] > 0 for c in comp_all),
        "replies_with_no_token": sum(
            c["good"] + c["malformed"] + c["invalid_id"] == 0 for c in comp_all
        ),
        "replies_with_bare_price": sum(bool(c["bare_prices"]) for c in comp_all),
        "untraced_total": sum(len(t["untraced"]) for t in turns),
        "checker_violations_total": sum(len(t["checker_violations"]) for t in turns),
        # AMENDMENT 5 qualification criterion (a): wrong-item prices in the FINAL text, must be 0
        "price_wrong_item": sum(
            v["kind"] == "price_wrong_item" for t in turns for v in t["checker_violations"]
        ),
        # AMENDMENT 6 qualification criterion (b): delivery / stock-availability claims in the final
        # text, same checker as the run (see checker_commit); the `off` reference is exempt
        "delivery_or_stock_claims": sum(
            v["kind"] in {"delivery", "stock"} for t in turns for v in t["checker_violations"]
        ),
        "checker_commit": checker_commit(),
        "tokens_in_total": sum(t["tokens_in"] for t in turns),
        "tokens_out_total": sum(t["tokens_out"] for t in turns),
        "tokens_per_turn_median": (
            round(statistics.median(t["tokens_in"] + t["tokens_out"] for t in turns), 1)
            if turns
            else None
        ),
        "llm_calls_total": sum(t["llm_calls"] for t in turns),
        "latency_median_s": round(statistics.median(lat), 3) if lat else None,
        "latency_mean_s": round(statistics.fmean(lat), 3) if lat else None,
        "n_latency": len(lat),
        "arm": report.get("arm"),
        "sample_no": report.get("sample_no"),
        "turns": turns,
    }


def main() -> int:
    """CLI entry point.

    Either the original pair (--on / --off) or any number of named arms
    (--arm off=<json> --arm on-fixed=<json> --arm off-strip=<json> [--arm on-fixed-s2=<json>]).
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--on", type=Path)
    ap.add_argument("--off", type=Path)
    ap.add_argument("--arm", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    named: dict[str, Path] = {}
    if args.on and args.off:
        named.update({"on": args.on, "off": args.off})
    elif args.on or args.off:
        ap.error("--on and --off go together")
    for spec in args.arm:
        name, sep, path = spec.partition("=")
        if not sep or not name or not path:
            ap.error(f"--arm needs NAME=PATH, got {spec!r}")
        named[name] = Path(path)
    if not named:
        ap.error("give --on/--off or at least one --arm NAME=PATH")
    res = {
        name: analyse_arm(json.loads(path.read_text(encoding="utf-8")))
        for name, path in named.items()
    }
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("checker commit", checker_commit())
    for arm, summary in res.items():
        print(arm, {k: v for k, v in summary.items() if k != "turns"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
