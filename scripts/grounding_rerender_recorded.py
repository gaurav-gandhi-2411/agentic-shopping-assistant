"""Re-render the RAW replies recorded in a live ON report with the current rendering code.

    python scripts/grounding_rerender_recorded.py reports/grounding_live_2026-12-05/on_sentence_mode.json \
        [--ids p01,p03] [--out <file>]

Offline and read-only (no network, no env, no LLM): the recorded raw model text goes through
``ground_reply`` again, so the old text (``text`` in the report, produced by the code at the report's
commit) can be compared with what the current code would show for the same model output. Prints, per
reply: old text, new text, and the flags.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.agents.grounded_render import ground_reply  # noqa: E402


def shown_items(run: dict[str, Any]) -> list[dict[str, Any]]:
    """Card dicts rebuilt from the report's compact ``shown`` list (id, name, price)."""
    return [
        {"article_id": s["id"], "display_name": s["name"], "price_inr": s["price_inr"]}
        for s in run["shown"]
    ]


def rerender(report: dict[str, Any], ids: set[str] | None = None) -> list[dict[str, Any]]:
    """Old vs new text for every run that has a raw reply (the first 5 shown items are in scope)."""
    out: list[dict[str, Any]] = []
    for run in report["runs"]:
        if (ids and run["id"] not in ids) or not run.get("raw"):
            continue
        res = ground_reply(run["raw"][0], shown_items(run)[:5], user_text=run["prompt"])
        out.append(
            {
                "id": run["id"],
                "prompt": run["prompt"],
                "raw": run["raw"][0],
                "old": run["text"],
                "new": res.text,
                "flags": res.flags,
            }
        )
    return out


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("report", type=Path)
    ap.add_argument("--ids", default="")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    rows = rerender(report, set(filter(None, args.ids.split(","))) or None)
    lines: list[str] = []
    for r in rows:
        lines += [
            f"## {r['id']} | {r['prompt']}",
            f"OLD: {r['old']}",
            f"NEW: {r['new']}",
            f"flags: {r['flags']}",
            "",
        ]
    text = "\n".join(lines)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
