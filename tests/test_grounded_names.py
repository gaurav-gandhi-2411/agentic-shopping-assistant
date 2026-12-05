"""Short names, repetition cleanup, and price-beside-item rendering (PR #148, AMENDMENT 5).

The recorded cases come from reports/grounding_live_2026-12-05/on_sentence_mode.json (real replies
of gpt-oss-20b); everything runs offline.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from src.agents.claim_checker import _sentences, check
from src.agents.grounded_names import (
    MAX_NAME_CHARS,
    collapse_repeats,
    name_parts,
    short_name,
    strip_head_repeat,
    strip_tail_repeat,
)
from src.agents.grounded_render import ground_reply
from src.agents.grounded_stream import StreamGrounder

REPORT = Path(__file__).resolve().parents[1] / "reports" / "grounding_live_2026-12-05"


def _item(name: str, price: float | None = 1000.0, aid: str = "1") -> dict[str, Any]:
    return {"article_id": aid, "display_name": name, "price_inr": price}


# ---------------------------------------------------------------- short names


@pytest.mark.parametrize(
    ("raw", "short", "tag"),
    [
        (
            "Peacock Blue Solid Slim Fit Formal Shirt | Metal (Blue shirt)",
            "Peacock Blue Solid Slim Fit Formal Shirt",
            "Blue shirt",
        ),
        (
            "Slim Fit Stretch Trousers (Dark Red trousers)",
            "Slim Fit Stretch Trousers",
            "Dark Red trousers",
        ),
        (
            "Dilbaro Juttis (Yellow footwear)",
            "Dilbaro Juttis",
            "Yellow footwear",
        ),  # colour + type tag
        ("Black Cotton Plain Kurta (Black kurta)", "Black Cotton Plain Kurta", "Black kurta"),
        (
            "Men's Cotton Floral printed kurtas ( Men Kurtas)",
            "Men's Cotton Floral printed kurtas",
            "Men Kurtas",
        ),
        (
            "Haldi Yellow Printed Silk Blend Kurta | The Kurta Company (Yellow kurta)",
            "Haldi Yellow Printed Silk Blend Kurta",
            "Yellow kurta",
        ),
        ("Plain  Tee   (Blue)", "Plain Tee", "Blue"),  # whitespace collapsed, bare colour tag
        ("Pollen in Love : Juttis (Yellow footwear)", "Pollen in Love : Juttis", "Yellow footwear"),
    ],
)
def test_short_name_strips_store_suffix_and_colour_tag(raw: str, short: str, tag: str) -> None:
    assert name_parts(_item(raw)) == (short, tag)
    assert short_name(_item(raw)) == short


@pytest.mark.parametrize(
    "raw",
    [
        "Cotton Shirt (Pack of 2)",  # not a colour tag: information
        "Linen Co-ord Set (Set of 3)",
        "Kurta Set (Regular Fit)",
        "Plain Riviera Sundress",
    ],
)
def test_parentheticals_that_carry_information_are_kept(raw: str) -> None:
    assert short_name(_item(raw)) == raw


def test_long_names_are_capped_on_a_word_and_never_end_on_a_connector() -> None:
    raw = (
        "Black Cotton Blend Embellished Kurta Patiyala Set With Dupatta And Extra Long Trim Detail"
    )
    out = short_name(_item(raw))
    assert len(out) <= MAX_NAME_CHARS and raw.startswith(out)
    assert out.split()[-1].lower() not in {"with", "and", "of", "for"}


def test_empty_or_missing_name_renders_empty() -> None:
    assert short_name({}) == "" and name_parts({"display_name": "  "}) == ("", "")


# ---------------------------------------------------------------- repetition helpers


def test_collapse_repeats_only_touches_multi_word_runs() -> None:
    assert collapse_repeats("the Black Cotton Plain Kurta Black Cotton Plain Kurta is nice") == (
        "the Black Cotton Plain Kurta is nice"
    )
    assert (
        collapse_repeats("it is very very nice") == "it is very very nice"
    )  # one word: left alone
    assert (
        collapse_repeats("Nice kurta. Nice kurta.") == "Nice kurta. Nice kurta."
    )  # sentence break


def test_strip_tail_repeat_prefix_and_near_copy() -> None:
    assert strip_tail_repeat("the plain Black Cotton Plain Kurta ", "Black Cotton Plain Kurta") == (
        "the plain "
    )
    assert strip_tail_repeat(
        "options are the Wine Glitter Sheath Dress ", "Wine Glitter Sheath Party Dress"
    ) == ("options are the ")
    # only two shared words, a comma in between, or a different noun: untouched
    assert strip_tail_repeat("a red kurta ", "Red Kurta Set") == "a "  # two words: prefix rule
    assert strip_tail_repeat("pair it with the cotton shirt, ", "Black Cotton Shirt") == (
        "pair it with the cotton shirt, "
    )


def test_strip_head_repeat_variants() -> None:
    name, tag = "Slim Fit Stretch Trousers", "Dark Red trousers"
    assert strip_head_repeat(" (Dark Red trousers) look good", name, tag) == " look good"
    assert strip_head_repeat(" dark red trousers, giving", name, tag) == ", giving"
    assert strip_head_repeat(" Slim Fit Stretch Trousers pair", name, tag) == " pair"
    assert strip_head_repeat(" red pleated trousers create", "Legacy Trousers", "Red trousers") == (
        " create"
    )
    assert strip_head_repeat(" pairs well", name, tag) == " pairs well"


# ---------------------------------------------------------------- rendering


def test_item_without_price_token_gets_the_catalogue_price_beside_it() -> None:
    item = _item("Gloss Wrap Skirt (Black skirt)", 1299.0, "9")
    out = ground_reply("Try [item:9] for brunch.", [item]).text
    assert out == "Try Gloss Wrap Skirt (₹1,299) for brunch."


def test_price_is_not_printed_twice_when_the_model_emitted_price_token() -> None:
    item = _item("Gloss Wrap Skirt (Black skirt)", 1299.0, "9")
    for text in (
        "Try [item:9] at [price:9].",
        "Try [item:9] ([price:9]) today.",
        "[price:9]: [item:9].",
    ):
        out = ground_reply(text, [item]).text
        assert out.count("₹1,299") == 1, out
        assert "(₹1,299) (₹" not in out


def test_item_with_no_price_in_the_catalogue_gets_no_price() -> None:
    assert ground_reply("Try [item:9] now.", [_item("Mystery Top", None, "9")]).text == (
        "Try Mystery Top now."
    )


def test_names_never_double_when_the_model_also_types_them() -> None:
    items = [_item("Black Cotton Plain Kurta (Black kurta)", 999.0, "5")]
    for raw in (
        "The plain Black Cotton Plain Kurta [item:5] offers a clean look.",
        "Try [item:5] Black Cotton Plain Kurta for work.",
        "Try [item:5] (Black kurta) for work.",
        "Try [item:5] black kurta for work.",
    ):
        out = ground_reply(raw, items).text
        assert out.lower().count("black cotton plain kurta") == 1, out
        assert "(Black kurta)" not in out
        assert "(₹999)" in out


def test_stream_sentence_mode_matches_the_batch_rendering() -> None:
    items = [_item("Slim Fit Stretch Trousers (Dark Red trousers)", 1499.0, "7")]
    raw = "Pair it with the [item:7] dark red trousers, a bold pop. Pick one."
    batch = ground_reply(raw, items).text
    g = StreamGrounder(items, hold_sentences=True)
    pieces = [p for ch in re.findall(r".{1,5}", raw) for p in g.feed(ch)] + g.finish()
    assert (
        "".join(pieces)
        == batch
        == "Pair it with the Slim Fit Stretch Trousers (₹1,499), a bold pop. Pick one."
    )


def test_stream_token_mode_keeps_names_only_so_the_live_view_stays_a_prefix() -> None:
    items = [_item("Slim Fit Stretch Trousers (Dark Red trousers)", 1499.0, "7")]
    g = StreamGrounder(items, hold_sentences=False)
    out = "".join(
        [p for ch in re.findall(r".{1,4}", "Pair [item:7] now.") for p in g.feed(ch)] + g.finish()
    )
    assert out == "Pair Slim Fit Stretch Trousers now." and not g.replaced


# ---------------------------------------------------------------- recorded real replies


def _recorded() -> list[dict[str, Any]]:
    data = json.loads((REPORT / "on_sentence_mode.json").read_text(encoding="utf-8"))
    return [r for r in data["runs"] if r.get("raw")]


def _items(run: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"article_id": s["id"], "display_name": s["name"], "price_inr": s["price_inr"]}
        for s in run["shown"]
    ]


@pytest.mark.parametrize("run", _recorded(), ids=lambda r: r["id"])
def test_recorded_reply_renders_clean(run: dict[str, Any]) -> None:
    items = _items(run)
    out = ground_reply(run["raw"][0], items[:5], user_text=run["prompt"])
    text = out.text
    assert not out.replaced and "[item" not in text and "[price" not in text
    assert "|" not in text, text  # store suffix
    assert not re.search(r"\((?:[A-Z][a-z]+ ){1,2}[a-z]+s?\)", text), text  # colour tags
    assert collapse_repeats(text) == text  # no immediately repeated multi-word run
    assert check(text, items[:5], user_text=run["prompt"]) == []
    # no sentence the model wrote is dropped (p02 and p03 lost one each before the two class fixes)
    assert len(_sentences(text)) == len(_sentences(run["raw"][0])), out.flags


def test_recorded_p01_exact_new_text() -> None:
    run = next(r for r in _recorded() if r["id"] == "p01")
    assert ground_reply(run["raw"][0], _items(run)[:5], user_text=run["prompt"]).text == (
        "For a sharp, budget‑friendly office look, the Peacock Blue Solid Slim Fit Formal Shirt "
        "(₹1,078) in Peacock Blue offers a modern slim cut that pairs effortlessly with the Slim "
        "Fit Stretch Trousers (₹1,499), giving a pop of color without breaking the bank. If you "
        "prefer a classic vibe, the Black Solid Slim Fit Formal Shirt (₹1,078) and the LEGACY "
        "Tailored Pleated Trousers (₹1,399) create a timeless ensemble that’s both comfortable "
        "and polished. Pick one and I can put together a complete look around it."
    )
