"""Doubled-name detector: the 2026-12-17 live miss must be flagged, clean live replies must not be."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.agents.doubled_names import find_doubled_names, sentences

FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "evals"
    / "fixtures"
    / "doubled_names_live_2026-12-17.json"
)
AQUA = "Aquamarine Blue Self Textured Cotton Blend Kurta"
AQUA_REPLY = (
    "The cheapest option is the Aquamarine Blue Self Textured Cotton Blend Kurta – the Aquamarine "
    "Blue Self Textured Cotton Blend Kurta at ₹787 offers a relaxed fit and a subtle hue that works "
    "for everyday wear. If you’re looking for something a bit more patterned, the Men Blue Floral "
    "Kurta at ₹1,249 is still affordable and adds a floral touch."
)


def _live() -> list[dict]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))["replies"]


def test_aquamarine_live_reply_is_flagged_without_card_names() -> None:
    # the follow-up turn returned no cards, so the name-agnostic rule has to catch it
    found = find_doubled_names(AQUA_REPLY)
    assert len(found) == 1
    assert found[0].rule == "run"
    assert found[0].phrase == AQUA.lower()
    assert found[0].sentence.startswith("The cheapest option")


def test_aquamarine_live_reply_is_flagged_by_name_when_names_known() -> None:
    found = find_doubled_names(AQUA_REPLY, [AQUA, "Men Blue Floral Kurta"])
    assert [(f.rule, f.phrase) for f in found] == [("name", AQUA.lower())]


def test_live_fixture_flags_exactly_the_hand_read_double() -> None:
    rows = _live()
    assert len(rows) == 23
    assert any(AQUA_REPLY[:60] in r["reply"] for r in rows)
    for r in rows:
        found = find_doubled_names(r["reply"], r["card_names"])
        assert bool(found) == r["doubled"], (r["id"], [f.phrase for f in found])


@pytest.mark.parametrize(
    "between",
    [
        " – the ",
        " - the ",
        " — ",
        " -- just the ",
        ", just the ",
        " – just ",
        " ",
        ": the ",
        " (the ",
    ],
)
def test_separator_variants_are_flagged(between: str) -> None:
    text = f"Try the {AQUA}{between}{AQUA} at ₹787."
    assert [f.rule for f in find_doubled_names(text, [AQUA])] == ["name"]
    assert [f.rule for f in find_doubled_names(text)] == ["run"]


def test_case_and_punctuation_do_not_hide_a_repeat() -> None:
    text = "Pick the Peacock-Blue Slim Fit Shirt, the PEACOCK BLUE SLIM FIT SHIRT at ₹899."
    assert len(find_doubled_names(text, ["Peacock Blue Slim Fit Shirt"])) == 1


def test_partial_typed_name_next_to_the_full_name_is_flagged() -> None:
    text = f"Go with the Self Textured Cotton Blend Kurta – the {AQUA} at ₹787."
    found = find_doubled_names(text)
    assert [f.phrase for f in found] == ["self textured cotton blend kurta"]


def test_same_name_in_two_sentences_is_not_flagged() -> None:
    text = f"The {AQUA} is ₹787. Pair the {AQUA} with white churidars."
    assert find_doubled_names(text, [AQUA]) == []


def test_two_different_items_sharing_words_are_not_flagged() -> None:
    text = "The Men Blue Floral Kurta at ₹1,249 and the Men Blue Striped Kurta at ₹999 both work."
    assert find_doubled_names(text, ["Men Blue Floral Kurta", "Men Blue Striped Kurta"]) == []


def test_two_items_sharing_a_long_name_tail_are_not_flagged() -> None:
    # live 2026-12-17 office-wear reply: same 5-word tail, a price and a clause apart
    text = (
        "The Off White Checked Slim Fit Formal Shirt at ₹656 keeps it crisp, while the Light "
        "Blue Checked Slim Fit Formal Shirt at ₹1,078 adds a twist."
    )
    assert find_doubled_names(text) == []


@pytest.mark.parametrize(
    "text",
    [
        "The Light Blue Checked Slim Fit Formal Shirt at ₹656, while the Dark Blue Checked Slim "
        "Fit Formal Shirt at ₹700.",
        "The Navy Checked Slim Fit Formal Shirt, the Grey Checked Slim Fit Formal Shirt.",
    ],
)
def test_two_items_differing_only_in_a_leading_modifier_are_not_flagged(text: str) -> None:
    # verifier round 1 (a8f0af5): both were flagged as one name repeated
    assert find_doubled_names(text) == []


@pytest.mark.parametrize(
    ("text", "phrase"),
    [
        ("Navy Slim Jeans – Navy Slim Jeans at ₹500.", "navy slim jeans"),
        ("The Blue Kurta – the Blue Kurta is ₹499.", "blue kurta"),
        ("Pick the Blue Kurta, just the Blue Kurta.", "blue kurta"),
    ],
)
def test_short_name_echo_without_cards_is_flagged(text: str, phrase: str) -> None:
    # follow-up turns carry no cards; a 2-3 word echo used to slip under the 4-word run rule
    assert [(f.rule, f.phrase) for f in find_doubled_names(text)] == [("run", phrase)]


def test_conjunction_between_two_mentions_is_not_an_echo() -> None:
    assert find_doubled_names("Compare the Blue Kurta and the Blue Kurta Set.") == []


def test_card_name_inside_a_longer_card_name_is_not_a_repeat() -> None:
    text = "The Blue Kurta and the Blue Kurta Set both suit a day function."
    assert find_doubled_names(text, ["Blue Kurta", "Blue Kurta Set"]) == []
    doubled = "The Blue Kurta Set – the Blue Kurta Set at ₹999."
    assert [f.phrase for f in find_doubled_names(doubled, ["Blue Kurta", "Blue Kurta Set"])] == [
        "blue kurta set"
    ]


@pytest.mark.parametrize(
    "text",
    [
        "Try the Blue Self Textured Kurta Rs. 787, the Blue Self Textured Kurta at Rs. 787.",
        "The Blue Self Textured Kurta (No. 5) – the Blue Self Textured Kurta suits you.",
        "Add a layer, e.g. the Blue Self Textured Kurta – the Blue Self Textured Kurta.",
    ],
)
def test_abbreviation_dots_do_not_split_a_sentence(text: str) -> None:
    assert [f.rule for f in find_doubled_names(text, ["Blue Self Textured Kurta"])] == ["name"]
    assert len(sentences(text)) == 1


def test_long_sentence_stays_fast() -> None:
    import time

    words = " ".join(f"word{i}" for i in range(1000))
    t0 = time.perf_counter()
    assert find_doubled_names(f"{words}.") == []
    assert time.perf_counter() - t0 < 2.0  # was ~5 s at 1000 words before MAX_RUN capped k


def test_repeated_stop_word_phrases_are_not_flagged() -> None:
    text = "It is in your budget and the shoes are in your budget and on the list too."
    assert find_doubled_names(text) == []


def test_one_finding_per_sentence_and_empty_input() -> None:
    text = f"{AQUA} {AQUA} {AQUA}. Nothing else here. {AQUA} – the {AQUA}!"
    assert len(find_doubled_names(text, [AQUA])) == 2
    assert find_doubled_names("") == []
    assert find_doubled_names("Hello.", ["", "x"]) == []


def test_live_check_report_cli_exits_1_on_the_live_fixture(tmp_path: Path) -> None:
    from scripts.ops import doubled_names_report as cli

    assert cli.main([str(FIXTURE)]) == 1
    out = cli.report([FIXTURE])
    assert (out["turns_with_reply"], out["doubled"], out["turns_doubled"]) == (23, 1, 1)
    assert out["findings"][0]["phrase"] == AQUA.lower()
    clean = tmp_path / "clean.json"
    clean.write_text(
        json.dumps(
            [{"reply": f"The {AQUA} is ₹787.", "cards": [{"prod_name": AQUA}]}, {"reply": ""}]
        ),
        encoding="utf-8",
    )
    assert cli.main([str(clean)]) == 0
    assert cli.report([clean])["turns_with_reply"] == 1


def test_sentence_split_keeps_prices_together() -> None:
    assert sentences("The kurta is ₹1,249. The bag is ₹489!\nDone") == [
        "The kurta is ₹1,249.",
        "The bag is ₹489!",
        "Done",
    ]
