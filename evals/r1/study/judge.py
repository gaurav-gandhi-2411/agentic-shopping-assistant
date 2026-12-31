"""Judge the R1 transcripts with one local model (RUBRIC.md). Local Ollama only, no paid or shared API.

    python evals/r1/study/judge.py --work-dir DIR --model gemma2:9b

Reads ``transcripts.jsonl``, appends to ``judge_<model>.jsonl``, continues where it stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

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


class InvalidVerdict(ValueError):
    """The model answered, but not with a verdict. The same question gets the same answer again."""


def card_line(i: int, card: dict[str, Any]) -> str:
    """One card with the words on the page. ``for`` stands in for the photo, which shows a shopper who the product is
    for and which the judges do not get. Never an id, score or other internal field."""

    def first(*names: str) -> str:
        return next((str(card[n]) for n in names if card.get(n) not in (None, "", "nan")), "?")

    title = first("prod_name", "display_name")
    kind = first("product_type", "garment_type")
    price = first("price_inr")
    return (
        f"{i}. {title} | type: {kind} | for: {first('gender', 'department')} | "
        f"colour: {first('colour')} | Rs {price} | "
        f"store: {first('store_display', 'store')}"
        + (" | marked: Over budget" if card.get("over_budget") else "")
    )


def inr(amount: float) -> str:
    """Indian digit groups, as on the page: 150000 -> 1,50,000."""
    digits = str(round(amount))
    head, tail = digits[:-3], digits[-3:]
    return ",".join([*re.findall(r"\d{1,2}(?=(?:\d\d)*$)", head), tail])


def empty_places(look: dict[str, Any]) -> str:
    """The page's lines about parts of a look that were left empty on purpose."""
    notes = look.get("suppressed_slots") or []
    return "".join(f"\n{str(s['slot']).replace('_', ' ').title()} — {s['reason']}" for s in notes)


def shown(row: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """(text, cards) as the page shows them: with a look's explanation and empty places, the row of further
    options under its own heading, and the partner's look, which the page shows as a second message."""
    state = row.get("final_state") or {}
    text, cards = row["answer"].strip(), list(row["cards"])
    looks = state.get("outfit_variants") or []
    text += empty_places(looks[0] if looks else state)
    if state.get("outfit_rationale"):
        text = f"{text}\n{state['outfit_rationale']}".strip()
    more = (state.get("more_options") or []) if looks else []
    if more and state.get("more_options_budget_inr") is None:
        cards = cards[: len(cards) - len(more)]  # the page does not show them without an amount
    elif more:
        budget = inr(state["more_options_budget_inr"])
        first = len(cards) - len(more) + 1
        text = f"{text}\n\n**More options under ₹{budget}** (products {first} to {len(cards)})".strip()
    partner = state.get("partner_look") or {}
    if partner.get("items"):
        title = partner.get("look_title") or "Your partner's look"
        first, last = len(cards) + 1, len(cards) + len(partner["items"])
        why = partner.get("outfit_rationale") or ""
        text = f"{text}\n\n**{title}** (products {first} to {last})\n{why}".strip() + empty_places(partner)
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
    """The verdict of one judge. ``InvalidVerdict`` when it is none, ``OSError`` when the server does not work."""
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
        raw = resp.read()
    try:
        content = json.loads(raw)["message"]["content"]
    except (ValueError, KeyError, TypeError):
        raise OSError("the local model server gave no answer") from None
    try:
        got = json.loads(content)
    except ValueError:
        raise InvalidVerdict("the verdict is not JSON") from None
    if not isinstance(got, dict) or not all(isinstance(got.get(c), bool) for c in CLASSES):
        raise InvalidVerdict("incomplete verdict")
    return got


def main(argv: list[str] | None = None) -> int:
    """CLI entry. 0 = every usable answer has its line, 1 = the local model server does not work: start again."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work-dir", required=True, type=Path)
    ap.add_argument("--model", required=True, choices=JUDGES)
    a = ap.parse_args(argv)
    work = common.work_dir(a.work_dir)
    template = (HERE / "judge_prompt.txt").read_text(encoding="utf-8")
    # What a judge is shown is decided by the prompt and by this file, so a verdict carries both.
    sha = hashlib.sha256(template.encode() + Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    out = work / f"judge_{a.model.replace(':', '_').replace('.', '')}.jsonl"
    before = common.read_lines(out)
    if any(v.get("prompt_sha") != sha for v in before):
        raise SystemExit(f"{out.name} holds verdicts of another version: move it away, then judge again")
    done = {v["id"] for v in before}
    rows, _ = common.usable(work)
    for r in rows:
        if r["id"] in done or r["error"]:
            continue
        verdict, error = None, None
        for _ in range(3):
            try:
                verdict, error = ask(a.model, *render(r, template)), None
                break
            except InvalidVerdict as exc:
                error = str(exc)
            except OSError as exc:
                print(r["id"], f"stopped, nothing saved for it: {type(exc).__name__}: {exc}", flush=True)
                return 1
        line = {"id": r["id"], "model": a.model, "judge": verdict, "error": error, "prompt_sha": sha}
        common.append(out, line)
        print(r["id"], error or "ok", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
