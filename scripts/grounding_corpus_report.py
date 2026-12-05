"""Run the V5 grounding corpora and print the pre-registered acceptance numbers.

    python scripts/grounding_corpus_report.py [--json out.json]

Rules (docs/grounding-v5-acceptance.md): (a) adversarial survivors == 0, (b) clean replies
unchanged apart from id substitution == all, (d) validator p95 < 5 ms. Deterministic, no LLM, no
network. Exit code 1 when any rule fails.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.agents.claim_checker import check  # noqa: E402
from src.agents.grounded_render import ground_reply  # noqa: E402
from tests import _grounding_v5_corpus as corpus  # noqa: E402

P95_BUDGET_MS = 5.0


STREAM_CHUNK_CHARS = 7  # a typical few-token chunk; the tests also split at every position


def _chunks(text: str, size: int) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


def _stream_mode_stats(hold_sentences: bool) -> dict[str, Any]:
    """One StreamGrounder mode over both corpora (7-character chunks) plus per-call timing."""
    from src.agents.grounded_stream import StreamGrounder

    items = corpus.ITEMS

    def run(c: dict[str, Any]) -> StreamGrounder:
        g = StreamGrounder(items, user_text=c["user_text"], hold_sentences=hold_sentences)
        for ch in _chunks(c["reply"], STREAM_CHUNK_CHARS):
            g.feed(ch)
        g.finish()
        return g

    survivors: list[str] = []
    fragments: list[str] = []
    mismatch: list[str] = []  # sentence mode must equal the batch validator's output
    for c in corpus.adversarial():
        g = run(c)
        if (
            [b for b in c["bad_spans"] if b in g.text]
            or check(g.text, items, user_text=c["user_text"])
            or [
                k
                for k in c["must_keep" if hold_sentences else "must_keep_plain"]
                if k not in g.text
            ]
        ):
            survivors.append(c["id"])
        if g.fragments:
            fragments.append(c["id"])
        batch = ground_reply(c["reply"], items, user_text=c["user_text"]).text
        if hold_sentences and g.text.split() != batch.split():
            mismatch.append(c["id"])
    changed = [
        c["id"]
        for c in corpus.clean()
        if run(c).text != c["expected" if hold_sentences else "expected_plain"]
    ]
    times: list[float] = []
    for _ in range(3):
        for c in corpus.adversarial() + corpus.clean():
            g = StreamGrounder(items, user_text=c["user_text"], hold_sentences=hold_sentences)
            for ch in _chunks(c["reply"], STREAM_CHUNK_CHARS):
                t0 = time.perf_counter()
                g.feed(ch)
                times.append((time.perf_counter() - t0) * 1000)
            t0 = time.perf_counter()
            g.finish()
            times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    p95 = times[int(0.95 * len(times)) - 1]
    return {
        "adversarial_survivors": len(survivors),
        "survivor_ids": survivors,
        "clean_changed": len(changed),
        "clean_changed_ids": changed,
        "adversarial_with_leadin_fragment": len(fragments),
        "batch_mismatch": len(mismatch),
        "call_samples": len(times),
        "call_ms_p50": round(times[len(times) // 2], 3),
        "call_ms_p95": round(p95, 3),
        "call_ms_max": round(times[-1], 3),
        "ok": not survivors and not changed and not mismatch and p95 < P95_BUDGET_MS,
    }


def evaluate_stream() -> dict[str, Any]:
    """Amendments 1-4: the default (sentence) mode and the optional token mode."""
    default = _stream_mode_stats(hold_sentences=True)  # AMENDMENT 4: sentence is the default
    token = _stream_mode_stats(hold_sentences=False)
    out: dict[str, Any] = {
        "stream_chunk_chars": STREAM_CHUNK_CHARS,
        "stream_default_mode": "sentence",
    }
    out |= {f"stream_default_{k}": v for k, v in default.items()}
    out |= {f"stream_token_{k}": v for k, v in token.items()}
    # the default mode must have no fragment at all; token mode only has to stay claim-safe
    out["stream_ok"] = bool(
        default["ok"] and default["adversarial_with_leadin_fragment"] == 0 and token["ok"]
    )
    return out


def evaluate() -> dict[str, Any]:
    """Score both corpora and time ground_reply; returns the report dict."""
    items = corpus.ITEMS
    adv, clean = corpus.adversarial(), corpus.clean()
    survivors: list[dict[str, Any]] = []
    for c in adv:
        out = ground_reply(c["reply"], items, user_text=c["user_text"]).text
        left = [b for b in c["bad_spans"] if b in out]
        oracle = [v.kind for v in check(out, items, user_text=c["user_text"])]
        lost = [k for k in c["must_keep"] if k not in out]
        if left or oracle or lost:
            survivors.append(
                {
                    "id": c["id"],
                    "reply": c["reply"],
                    "output": out,
                    "spans_left": left,
                    "oracle": oracle,
                    "keep_lost": lost,
                }
            )
    changed: list[dict[str, str]] = []
    for c in clean:
        out = ground_reply(c["reply"], items, user_text=c["user_text"]).text
        if out != c["expected"]:
            changed.append({"id": c["id"], "expected": c["expected"], "output": out})

    cases = [(c["reply"], c["user_text"]) for c in adv + clean]
    for reply, user in cases:  # warm-up
        ground_reply(reply, items, user_text=user)
    times: list[float] = []
    for reply, user in cases * 5:
        t0 = time.perf_counter()
        ground_reply(reply, items, user_text=user)
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    p95 = times[int(0.95 * len(times)) - 1]
    stream = evaluate_stream()
    return {
        **stream,
        "adversarial_n": len(adv),
        "adversarial_survivors": len(survivors),
        "survivor_detail": survivors,
        "clean_n": len(clean),
        "clean_changed": len(changed),
        "clean_changed_detail": changed,
        "latency_samples": len(times),
        "latency_ms_p50": round(times[len(times) // 2], 3),
        "latency_ms_p95": round(p95, 3),
        "latency_ms_max": round(times[-1], 3),
        "latency_budget_ms": P95_BUDGET_MS,
        "ok": not survivors and not changed and p95 < P95_BUDGET_MS and stream["stream_ok"],
    }


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    rep = evaluate()
    print(json.dumps({k: v for k, v in rep.items() if not k.endswith("_detail")}, indent=2))
    for s in rep["survivor_detail"]:
        print("SURVIVOR", json.dumps(s, ensure_ascii=False))
    for c in rep["clean_changed_detail"]:
        print("CLEAN CHANGED", json.dumps(c, ensure_ascii=False))
    if args.json:
        args.json.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
