"""Count doubled item names in live-check output; exit 1 if any reply repeats a name.

    python scripts/ops/doubled_names_report.py p1.json p2.json probes.json

Each file is a JSON list of turns (or {"replies": [...]}) with a "reply" string and optionally
"cards" (each with "prod_name" / "display_name") or "card_names". Follow-up turns often carry no
cards; the detector's name-agnostic rule covers them. Stdlib only, no network, reads only the
files named on the command line.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.agents.doubled_names import find_doubled_names  # noqa: E402


def _turns(doc: Any) -> list[dict[str, Any]]:
    rows = doc.get("replies") if isinstance(doc, dict) else doc
    if not isinstance(rows, list):
        raise ValueError("expected a JSON list of turns or an object with a 'replies' list")
    return [r for r in rows if isinstance(r, dict)]


def _names(turn: dict[str, Any]) -> list[str]:
    names = [str(n) for n in turn.get("card_names") or []]
    for card in turn.get("cards") or []:
        if isinstance(card, dict):
            names += [str(card.get(k) or "") for k in ("prod_name", "display_name", "name")]
    return [n for n in names if n]


def report(paths: list[Path]) -> dict[str, Any]:
    n_turns, flagged = 0, []
    for path in paths:
        for i, turn in enumerate(_turns(json.loads(path.read_text(encoding="utf-8")))):
            reply = str(turn.get("reply") or "")
            if not reply:
                continue
            n_turns += 1
            for d in find_doubled_names(reply, _names(turn)):
                flagged.append(
                    {
                        "file": path.name,
                        "turn": i,
                        "user": turn.get("user"),
                        "rule": d.rule,
                        "phrase": d.phrase,
                        "sentence": d.sentence,
                    }
                )
    return {
        "turns_with_reply": n_turns,
        "doubled": len(flagged),
        "turns_doubled": len({(f["file"], f["turn"]) for f in flagged}),
        "findings": flagged,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Count doubled item names in live-check output.")
    ap.add_argument("files", nargs="+", type=Path)
    out = report(ap.parse_args(argv).files)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 1 if out["doubled"] else 0


if __name__ == "__main__":
    sys.exit(main())
