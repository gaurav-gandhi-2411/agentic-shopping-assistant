"""Judge the R1 transcripts with one local model (RUBRIC.md). Local Ollama only, no paid or shared API.

    python evals/r1/study/judge.py --work-dir DIR --model gemma2:9b

Reads ``transcripts.jsonl``, appends to ``judge_<model>.jsonl``, continues where it stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
OLLAMA = "http://127.0.0.1:11434/api/chat"
JUDGES = ("qwen2.5:14b", "gemma2:9b", "llama3.1:8b")
CLASSES = (
    "wrong_gender",
    "wrong_item",
    "wrong_occasion",
    "missed_constraint",
    "over_budget",
    "incomplete",
    "misleading_text",
    "unhelpful_text",
)
NOTES = ("asked", "cards_check", "text_check")
MAX_CARDS = 20
SCHEMA = {
    "type": "object",
    # The notes come first: a small model that has to decide before it has looked misses plain errors.
    "properties": {**{n: {"type": "string"} for n in NOTES}, **{c: {"type": "boolean"} for c in CLASSES}},
    "required": [*NOTES, *CLASSES],
}


def card_line(i: int, card: dict[str, Any]) -> str:
    """One card as a shopper could describe it. Never an id, score or internal field."""

    def first(*names: str) -> str:
        return next((str(card[n]) for n in names if card.get(n) not in (None, "", "nan")), "?")

    title = first("display_name", "prod_name")
    kind = first("product_type", "garment_type")
    price = first("price_inr")
    return (
        f"{i}. {title} | type: {kind} | for: {first('gender', 'department')} | "
        f"colour: {first('colour')} | Rs {price} | "
        f"store: {first('store_display', 'store')}"
    )


def shown(row: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """(text, cards) as the page shows them: with a look's explanation, and the partner's look,
    which the page shows as a second message."""
    state = row.get("final_state") or {}
    text, cards = row["answer"].strip(), list(row["cards"])
    if state.get("outfit_rationale"):
        text = f"{text}\n{state['outfit_rationale']}".strip()
    partner = state.get("partner_look") or {}
    if partner.get("items"):
        title = partner.get("look_title") or "Your partner's look"
        first, last = len(cards) + 1, len(cards) + len(partner["items"])
        why = partner.get("outfit_rationale") or ""
        text = f"{text}\n\n**{title}** (products {first} to {last})\n{why}".strip()
        cards += partner["items"]
    return text, cards


def render(row: dict[str, Any], template: str) -> tuple[str, str]:
    """(system, user) text for one transcript."""
    system, user = template.split("=====SYSTEM=====\n")[1].split("=====USER=====\n")
    answer, all_cards = shown(row)
    cards = [card_line(i, c) for i, c in enumerate(all_cards[:MAX_CARDS], 1)]
    fields = {
        "{query}": row["query"],
        "{answer}": answer or "(no text)",
        "{n}": str(len(cards)),
        "{cards}": "\n".join(cards) or "(none)",
    }
    # Split on the placeholders once, so that text of a shopper or store is never read as one.
    head, rest = user.split("{query}")
    mid, rest = rest.split("{answer}")
    before_n, rest = rest.split("{n}")
    before_cards, tail = rest.split("{cards}")
    text = head + fields["{query}"] + mid + fields["{answer}"] + before_n + fields["{n}"]
    return system.strip(), (text + before_cards + fields["{cards}"] + tail).strip()


def ask(model: str, system: str, user: str) -> dict[str, Any]:
    """The verdict of one judge. Raises when it is not a valid one."""
    body = {
        "model": model,
        "stream": False,
        "keep_alive": "10m",
        "format": SCHEMA,
        "options": {"temperature": 0, "seed": 42, "num_predict": 900, "num_ctx": 4096},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    req = urllib.request.Request(  # noqa: S310 - a constant local address
        OLLAMA, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=600) as resp:  # noqa: S310
        got = json.loads(json.loads(resp.read())["message"]["content"])
    if not all(isinstance(got.get(c), bool) for c in CLASSES):
        raise ValueError("incomplete verdict")
    return got


def main(argv: list[str] | None = None) -> int:
    """CLI entry."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work-dir", required=True, type=Path)
    ap.add_argument("--model", required=True, choices=JUDGES)
    a = ap.parse_args(argv)
    template = (HERE / "judge_prompt.txt").read_text(encoding="utf-8")
    sha = hashlib.sha256(template.encode()).hexdigest()
    out = a.work_dir / f"judge_{a.model.replace(':', '_').replace('.', '')}.jsonl"
    done = {json.loads(x)["id"] for x in out.read_text("utf-8").splitlines()} if out.exists() else set()
    rows = [json.loads(x) for x in (a.work_dir / "transcripts.jsonl").read_text("utf-8").splitlines()]
    for r in rows:
        if r["id"] in done or r["error"]:
            continue
        verdict, error = None, None
        for _ in range(3):
            try:
                verdict, error = ask(a.model, *render(r, template)), None
                break
            except (OSError, ValueError, KeyError) as exc:
                error = f"{type(exc).__name__}: {exc}"
        line = {"id": r["id"], "model": a.model, "judge": verdict, "error": error, "prompt_sha": sha}
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        print(r["id"], error or "ok", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
