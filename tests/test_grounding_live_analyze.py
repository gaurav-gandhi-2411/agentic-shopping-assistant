"""scripts/grounding_live_analyze.py: compliance and untraced-number logic. Offline."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "grounding_live_analyze",
    Path(__file__).resolve().parents[1] / "scripts" / "grounding_live_analyze.py",
)
assert _SPEC and _SPEC.loader
an = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(an)

IDS = {"101", "202"}


def test_compliant_reply() -> None:
    c = an.raw_compliance("Try [item:101] at [price:101], or [item:202].", IDS)
    assert c["compliant"] and c["good"] == 3


def test_invalid_id_malformed_token_and_bare_price_are_not_compliant() -> None:
    assert not an.raw_compliance("[item:999] is nice", IDS)["compliant"]
    assert an.raw_compliance("[item:999] is nice", IDS)["invalid_id"] == 1
    assert an.raw_compliance("[item: 10 1] x [item:101]", IDS)["malformed"] == 1
    assert not an.raw_compliance("[item:101] costs Rs 1,499", IDS)["compliant"]
    assert not an.raw_compliance("No tokens at all.", IDS)["compliant"]


def _run(text: str, prompt: str = "show kurta") -> dict[str, object]:
    return {
        "text": text,
        "prompt": prompt,
        "shown": [{"id": "0123456", "name": "Cotton Kurta", "price_inr": 1499.0}],
    }


def test_untraced_numbers_flag_digits_and_word_numbers() -> None:
    assert an.untraced_numbers(_run("Cotton Kurta is Rs 1,499.")) == []
    assert an.untraced_numbers(_run("It is only Rs 1,299 today"))[0]["number"] == "1,299"
    words = an.untraced_numbers(_run("It costs two thousand rupees"))
    assert [w["number"].strip() for w in words] == ["2000"]


def test_pronoun_one_and_name_word_one_are_not_claims() -> None:
    assert an.untraced_numbers(_run("Pick one and I can help")) == []
    assert an.untraced_numbers(_run("The Lavender One-Piece Dress is nice")) == []


def test_bare_price_echoing_the_shopper_budget_stays_compliant() -> None:
    c = an.raw_compliance(
        "[item:101] fits your ₹1,500 budget", IDS, "I have fifteen hundred rupees"
    )
    assert c["compliant"] and c["bare_prices"] == []
    c2 = an.raw_compliance("[item:101] is ₹1,299", IDS, "I have fifteen hundred rupees")
    assert not c2["compliant"]


def test_shopper_number_echo_is_traced() -> None:
    assert an.untraced_numbers(_run("Under 1500 you have this", "office wear under 1500")) == []


def _report(arm: str, text: str, latency: float = 1.0) -> dict[str, object]:
    return {
        "arm": arm,
        "sample_no": 1,
        "commit": "abc",
        "status": "ok",
        "runs": [
            {
                "id": "p01",
                "prompt": "show kurta",
                "raw": [],
                "text": text,
                "latency_s": latency,
                "llm_events": [
                    {"event": "llm_call", "input_tokens": 100, "output_tokens": 20},
                    {"event": "llm_call", "input_tokens": 50, "output_tokens": 10},
                ],
                "shown": [
                    {"id": "1", "name": "Cotton Kurta", "price_inr": 1499.0},
                    {"id": "2", "name": "Linen Shirt", "price_inr": 999.0},
                ],
            }
        ],
    }


def test_amendment_5_metrics_wrong_item_price_tokens_and_latency() -> None:
    bad = an.analyse_arm(_report("off", "The Cotton Kurta is Rs 999 today.", 2.0))
    assert bad["price_wrong_item"] == 1  # 999 is the Linen Shirt's price
    assert bad["tokens_per_turn_median"] == 180.0 and bad["n_latency"] == 1
    assert bad["latency_median_s"] == 2.0 and bad["arm"] == "off" and bad["sample_no"] == 1
    good = an.analyse_arm(_report("off-strip", "The Cotton Kurta is a relaxed pick."))
    assert good["price_wrong_item"] == 0


def test_delivery_or_stock_claims_are_counted_with_the_checker_commit() -> None:
    dirty = an.analyse_arm(_report("off", "The Cotton Kurta ships free. It is in stock now."))
    assert dirty["delivery_or_stock_claims"] == 2
    clean = an.analyse_arm(_report("off-strip", "The Cotton Kurta is a relaxed pick."))
    assert clean["delivery_or_stock_claims"] == 0
    assert re.fullmatch(r"(?:[0-9a-f]{40}|unknown)(?:\+dirty)?", clean["checker_commit"])


def test_cli_takes_any_number_of_named_arms(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import json
    import sys

    paths = {}
    for name in ("off", "on-fixed", "off-strip"):
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(_report(name, "The Cotton Kurta is a relaxed pick.")), "utf-8")
        paths[name] = p
    out = tmp_path / "m.json"
    argv = ["x", "--out", str(out)] + [a for n, p in paths.items() for a in ("--arm", f"{n}={p}")]
    monkeypatch.setattr(sys, "argv", argv)
    assert an.main() == 0
    assert set(json.loads(out.read_text("utf-8"))) == {"off", "on-fixed", "off-strip"}
