"""Blind-judge tooling for the fashion allowlist gate (docs/fashion-allowlist.md, gates a and b).

Makes NO API call and imports nothing from the app: it only (1) writes judge prompts for a blind
sample file and (2) scores judge output files. The judges are run by hand, one model family each.

    # 1. prompts (blind sample in, batched prompt files out)
    python scripts/judge_fashion_sample.py prompts --sample sample_excluded_200.jsonl --out-dir P/
    # 2. scoring (one --judge name=path per model family; >= 2 judges, 3 per the pre-registration)
    python scripts/judge_fashion_sample.py score --kind excluded --sample sample_excluded_200.jsonl \
        --key answer_key.jsonl --judge a=a.jsonl --judge b=b.jsonl --judge c=c.jsonl --out res.json

Judge output: one JSON object per item, ``{"id": "...", "label": "fashion|not_fashion|unsure"}``,
one per line or in a JSON array, optionally inside a code fence.

Error definition (pre-registered): consensus = the label with >= 2 of 3 votes, else "none".
  kind=excluded (newly excluded rows): error = consensus "fashion" or "none"   (wrongly excluded).
  kind=eligible (still eligible rows): error = consensus "not_fashion" or "none" (leaked).
Pass: error rate <= 1% (point estimate); the Wilson 95% bound is reported next to it. A consensus of
"unsure" is not an error under the pre-registered definition; the stricter count that treats it as
one is reported alongside (``errors_unsure_counted``).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

LABELS = ("fashion", "not_fashion", "unsure")
_ALIASES = {
    "fashion": "fashion",
    "not_fashion": "not_fashion",
    "not fashion": "not_fashion",
    "non_fashion": "not_fashion",
    "non-fashion": "not_fashion",
    "nonfashion": "not_fashion",
    "unsure": "unsure",
    "unknown": "unsure",
    "uncertain": "unsure",
}
Z95 = 1.959963984540054
PASS_RATE = 0.01
BATCH = 25

INSTRUCTIONS = """You are labelling items from an online fashion catalogue for a shopping assistant.
For each item decide whether it is a FASHION item a shopper would browse as clothing, footwear,
jewellery or a wearable accessory.

fashion      = a garment (kurta, saree, dress, shirt, trousers, ...), footwear, jewellery (including
               imitation jewellery, hair ornaments, bindis), or a wearable accessory (dupatta, stole,
               scarf, belt, bag/clutch/wallet, watch, sunglasses, tie, socks, hair accessory).
not_fashion  = anything else: gift boxes, hampers and gift sets, packaging, empty boxes/organisers,
               phone cases, home decor, idols, candles, beauty and skincare, stationery, toys, food,
               gift cards, wedding props that are not worn.
unsure       = you genuinely cannot tell from the fields given.

Judge only from the fields shown (store, product_type, title, tags). Do not guess a verdict you
cannot support; use unsure instead. Answer with one JSON object per item, one per line, nothing
else: {"id": "<id>", "label": "fashion" | "not_fashion" | "unsure"}
"""


def wilson_interval(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials (lower, upper); (0, 1) when n == 0."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def normalise_label(raw: object) -> str | None:
    """Map a judge's label to fashion / not_fashion / unsure; None when unrecognised."""
    return _ALIASES.get(str(raw).strip().lower().replace("-", "_").replace(" ", "_")) or _ALIASES.get(
        str(raw).strip().lower()
    )


def consensus(votes: list[str]) -> str:
    """The label with >= 2 votes among three (>= 2 of any number of judges), else "none"."""
    if not votes:
        return "none"
    label, count = Counter(votes).most_common(1)[0]
    if count >= 2 and count > len(votes) / 2:
        return label
    return "none"


def is_error(kind: str, cons: str, *, count_unsure: bool = False) -> bool:
    """Pre-registered error rule for a sample kind (see module docstring)."""
    if kind not in ("excluded", "eligible"):
        raise ValueError(f"kind must be excluded or eligible, got {kind!r}")
    bad = "fashion" if kind == "excluded" else "not_fashion"
    return cons == bad or cons == "none" or (count_unsure and cons == "unsure")


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa for two raters over the same items; nan when chance agreement is 1."""
    if len(a) != len(b) or not a:
        raise ValueError("kappa needs two equal-length non-empty label lists")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[c] / n) * (cb[c] / n) for c in set(ca) | set(cb))
    if pe >= 1.0:
        return 1.0 if po >= 1.0 else float("nan")
    return (po - pe) / (1.0 - pe)


def krippendorff_alpha_nominal(units: list[list[str]]) -> float:
    """Krippendorff's alpha, nominal data, any number of raters, missing values allowed.

    ``units`` holds, per item, the labels the judges gave it (units with < 2 labels are ignored).
    Returns 1.0 when there is no variation at all (every label identical).
    """
    o: defaultdict[tuple[str, str], float] = defaultdict(float)
    for u in units:
        m = len(u)
        if m < 2:
            continue
        for i, j in combinations(range(m), 2):
            o[(u[i], u[j])] += 1.0 / (m - 1)
            o[(u[j], u[i])] += 1.0 / (m - 1)
    n_c: defaultdict[str, float] = defaultdict(float)
    for (c, _k), v in o.items():
        n_c[c] += v
    n = sum(n_c.values())
    if n <= 1:
        return float("nan")
    disagree_obs = sum(v for (c, k), v in o.items() if c != k)
    disagree_exp = sum(n_c[c] * n_c[k] for c in n_c for k in n_c if c != k)
    if disagree_exp == 0:
        return 1.0
    return 1.0 - (n - 1) * disagree_obs / disagree_exp


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def load_judgments(path: Path) -> dict[str, str]:
    """{id: label} from a judge output file (JSONL, JSON array or object, code fences tolerated)."""
    text = path.read_text("utf-8")
    out: dict[str, str] = {}
    for m in re.finditer(r"\{[^{}]*\}", text):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if "id" not in obj or "label" not in obj:
            continue
        label = normalise_label(obj["label"])
        if label is not None:
            out[str(obj["id"])] = label
    return out


def render_prompts(items: list[dict[str, Any]], batch: int = BATCH) -> list[tuple[list[str], str]]:
    """Batches of (ids, prompt text). The prompt carries only id/store/product_type/title/tags."""
    out: list[tuple[list[str], str]] = []
    for start in range(0, len(items), batch):
        chunk = items[start : start + batch]
        lines = [INSTRUCTIONS, f"Items ({len(chunk)}):", ""]
        for it in chunk:
            lines.append(
                json.dumps(
                    # a census file carries no tags field: omit it rather than send an empty one
                    {k: it[k] for k in ("id", "store", "product_type", "title", "tags") if k in it},
                    ensure_ascii=False,
                )
            )
        out.append(([str(it["id"]) for it in chunk], "\n".join(lines) + "\n"))
    return out


def score(
    kind: str,
    sample: list[dict[str, Any]],
    judgments: dict[str, dict[str, str]],
    key: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Consensus, agreement and error rates (with Wilson bounds) for one sample and its judges."""
    names = sorted(judgments)
    ids = [str(s["id"]) for s in sample]
    missing = {nm: [i for i in ids if i not in judgments[nm]] for nm in names}
    per_item: dict[str, list[str]] = {i: [judgments[nm][i] for nm in names if i in judgments[nm]] for i in ids}
    cons = {i: consensus(v) for i, v in per_item.items()}
    n = len(ids)
    errors = [i for i in ids if is_error(kind, cons[i])]
    errors_strict = [i for i in ids if is_error(kind, cons[i], count_unsure=True)]
    lo, hi = wilson_interval(len(errors), n)
    lo_s, hi_s = wilson_interval(len(errors_strict), n)
    bad = "fashion" if kind == "excluded" else "not_fashion"
    kappas: dict[str, float] = {}
    for a, b in combinations(names, 2):
        both = [i for i in ids if i in judgments[a] and i in judgments[b]]
        if both:
            kappas[f"{a}~{b}"] = cohen_kappa([judgments[a][i] for i in both], [judgments[b][i] for i in both])
    by_id = {str(s["id"]): s for s in sample}
    err_rows = []
    for i in errors_strict:
        row: dict[str, Any] = {"id": i, "consensus": cons[i], "votes": dict(zip(names, [judgments[nm].get(i) for nm in names], strict=True))}
        row.update({k: by_id[i].get(k) for k in ("store", "product_type", "title")})
        if key and i in key:
            row["classifier"] = {k: key[i].get(k) for k in ("fashion_class", "source", "reason")}
        err_rows.append(row)
    # Census view (Amendment 2): the same error definition broken out per store and per product_type,
    # so "no store above 5%" and the per-type table come from the judged rows, not from a re-run.
    err_set = set(errors)

    def breakdown(field: str) -> dict[str, dict[str, Any]]:
        tally: dict[str, list[int]] = {}
        for i in ids:
            row = tally.setdefault(str(by_id[i].get(field, "")), [0, 0])
            row[0] += 1
            row[1] += i in err_set
        return {
            k: {"n": v[0], "errors": v[1], "error_rate": v[1] / v[0]}
            for k, v in sorted(tally.items(), key=lambda kv: (-kv[1][0], kv[0]))
        }

    return {
        "per_store": breakdown("store"),
        "per_product_type": breakdown("product_type"),
        "kind": kind,
        "n": n,
        "judges": names,
        "missing_judgments": {nm: len(v) for nm, v in missing.items()},
        "consensus_counts": dict(Counter(cons.values())),
        "errors": len(errors),
        "error_rate": len(errors) / n if n else float("nan"),
        "wilson95": {"lower": lo, "upper": hi},
        "pass_point_estimate": (len(errors) / n <= PASS_RATE) if n else False,
        "errors_unsure_counted": len(errors_strict),
        "error_rate_unsure_counted": len(errors_strict) / n if n else float("nan"),
        "wilson95_unsure_counted": {"lower": lo_s, "upper": hi_s},
        "per_judge_contradictions": {
            nm: sum(1 for i in ids if judgments[nm].get(i) == bad) for nm in names
        },
        "krippendorff_alpha_nominal": krippendorff_alpha_nominal(list(per_item.values())),
        "pairwise_cohen_kappa": kappas,
        "error_rows": err_rows,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--sample", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--batch", type=int, default=BATCH)
    s = sub.add_parser("score")
    s.add_argument("--kind", required=True, choices=("excluded", "eligible"))
    s.add_argument("--sample", required=True)
    s.add_argument("--key", default=None)
    s.add_argument("--judge", action="append", required=True, help="name=path (repeat per judge)")
    s.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "prompts":
        items = load_jsonl(Path(args.sample))
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(args.sample).stem
        for n, (_ids, text) in enumerate(render_prompts(items, args.batch)):
            (out_dir / f"{stem}_batch{n:02d}.txt").write_text(text, "utf-8")
        print(f"wrote {-(-len(items) // args.batch)} prompt files to {out_dir}")
        return 0
    judgments = {}
    for spec in args.judge:
        name, _, path = spec.partition("=")
        if not name or not path:
            raise SystemExit(f"--judge needs name=path, got {spec!r}")
        judgments[name] = load_judgments(Path(path))
    key = {str(k["id"]): k for k in load_jsonl(Path(args.key))} if args.key else None
    res = score(args.kind, load_jsonl(Path(args.sample)), judgments, key)
    text = json.dumps(res, indent=1, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text, "utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
