"""Index-load hygiene (HYGIENE_RETYPE, HYGIENE_GENDER_FIX) and the shared gender rule. Hermetic."""

from __future__ import annotations

import json
import logging
import unittest.mock as mock

import pandas as pd
import pytest

from src.catalogue.fashion_allowlist import classify_fashion
from src.catalogue.hygiene import (
    RETYPE_ENV,
    derive_category,
    dupatta_set_type,
    retype_dupatta,
    retype_enabled,
)
from src.refresh import gender_hygiene as gh
from src.refresh.gender_hygiene import (
    AMBIGUOUS,
    CORRECTED,
    GENDER_FIX_ENV,
    gender_fix_enabled,
    resolve_gender,
    resolve_gender_frame,
)
from src.retrieval.hybrid_search import HybridRetriever

# ---------------------------------------------------------------------------
# Dupatta re-typing
# ---------------------------------------------------------------------------
RETYPED = [
    ("Straight Suit Set With Dupatta", "suits"),
    ("Pink Printed Cotton A-Line Suit With Dupatta", "suits"),
    ("Kurta Trousers Dupatta", "kurta"),
    ("Anarkali Kurta & Dupatta", "anarkali"),
    ("Sharara & Dupatta", "sharara"),
    ("Silk Blend Embroidered Kurta & Dupatta", "kurta"),
    ("Men's Maroon Viscose Kurta, Pant And Dupatta Set", "kurta"),
    ("Men's Grey Rayon Indo Western,Pyjama And Dupatta Set", "indowestern"),
    ("Girls Yellow Ready To Wear Lehenga Choli & Dupatta", "lehenga"),
    ("Set of 3: Kota Dupatta matched with White Kota Kurta and White Pant", "kurta"),
    ("Set Of 3: Adya Khaki Print Cotton Top, Black Skirt & Dupatta", "coord"),
]
KEPT = [
    "Banarasi Silk Dupatta",
    "Phulkari Dupatta",
    "Black Kashmiri Patterned Dupatta for Sherwani, Wedding & Festive Wear.",
    "Saadgi Green & Gold-Toned Embroidered Dupatta with Chikankari",
    "Miaz Lifestyle Green Printed Bandhani Dupatta with Gotta Patti Set Of 2",
    "Men's Pink Dupatta",
    "Green Net Dupatta to match with Lehenga",
    "Maroon Dupatta Matching Kurta",
]


@pytest.mark.parametrize(("title", "expected"), RETYPED)
def test_dupatta_typed_full_suits_are_retyped(title: str, expected: str) -> None:
    assert retype_dupatta("dupatta", title) == expected
    assert retype_dupatta("Dupatta", title) == expected


@pytest.mark.parametrize("title", KEPT)
def test_standalone_dupattas_are_not_retyped(title: str) -> None:
    assert retype_dupatta("dupatta", title) is None
    assert dupatta_set_type(title) is None


def test_only_dupatta_typed_rows_are_considered() -> None:
    assert retype_dupatta("kurta", "Kurta Trousers Dupatta") is None
    assert retype_dupatta("saree", "Saree With Dupatta") is None


def test_derive_category_builder_applies_the_same_shapes() -> None:
    """Build time: the title shapes ending in the word dupatta are garments, not accessories."""
    r = derive_category("dupatta", "Anarkali Kurta & Dupatta")
    assert r.category == "garment" and not r.quarantine_reason
    assert derive_category("dupatta", "Banarasi Silk Dupatta").category == "accessory"


def test_retype_kill_switch_default_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(RETYPE_ENV, raising=False)
    assert retype_enabled() is True
    monkeypatch.setenv(RETYPE_ENV, "0")
    assert retype_enabled() is False


# ---------------------------------------------------------------------------
# Gender rule: branches, parity, switch
# ---------------------------------------------------------------------------
def test_leading_word_corrects_label() -> None:
    d = resolve_gender("Men's Maroon Kurta", "women", "kurta", ())
    assert (d.outcome, d.after) == (CORRECTED, "men")
    d = resolve_gender("Women Black Solid Dress", "men", "dress", ())
    assert (d.outcome, d.after) == (CORRECTED, "women")


@pytest.mark.parametrize(
    "title",
    [
        "Man Repeller Tote",
        "Boy Friend Jeans",
        "Ladies Man Shirt",
        "Boyfriend Fit Jeans",
        "Girlfriend Collective Leggings",
        "Womenswear Inspired Shirt",
    ],
)
def test_denylisted_or_non_gender_leading_words_never_change_the_label(title: str) -> None:
    d = resolve_gender(title, "women", "", ())
    assert d.outcome != CORRECTED and d.after == "women"


def test_hyphenated_first_word_never_decides() -> None:
    d = resolve_gender("Men-Style Oversized Shirt", "women", "shirt", ())
    assert d.outcome == AMBIGUOUS and d.after == "women" and d.reason == gh.HYPHENATED_REASON


def test_unisex_marker_is_a_tie_break_that_leaves_the_label() -> None:
    d = resolve_gender("Men's Unisex Hoodie", "women", "hoodie", ())
    assert d.outcome == AMBIGUOUS and d.after == "women" and d.reason == "unisex_marker"
    d = resolve_gender("Men's Hoodie", "women", "unisex hoodie", ())
    assert d.outcome == AMBIGUOUS and d.after == "women"


def test_product_type_and_tags_break_ties() -> None:
    assert resolve_gender("Men Cotton Shirt", "women", "womens shirt", ()).outcome == AMBIGUOUS
    d = resolve_gender("Men Cotton Shirt", "women", "mens shirt", ())
    assert (d.outcome, d.after) == (CORRECTED, "men")
    assert resolve_gender("Men Shirt", "women", "shirt", ("womens", "mens")).outcome == AMBIGUOUS


@pytest.mark.parametrize("label", ["unknown", "", "mixed"])
def test_non_men_women_labels_are_never_conflicts(label: str) -> None:
    assert resolve_gender("Men's Shirt", label, "", ()).outcome == "no_conflict"


_PARITY_TITLES = (
    [
        "Men's Black Kurta",
        "Mens Cotton Shirt",
        "Women Printed Top",
        "Women's Palazzo",
        "Girl's' Green Dress",
        "Girls Lehenga",
        "Boys Shirt",
        "Boy-friend Jeans",
        "Man Repeller Bag",
        "Men-Style Shirt",
        "Men Unisex Tee",
        "(Men) Special Kurta",
        "Men’s Silk Kurta",
        "Ladies Purse",
        "Lady Bag",
        "Gents Wallet",
        "Female Tee",
        "Male Tee",
        "Blue Cotton Kurta",
        "T-Shirt For Men",
    ]
    * 5
)


@pytest.mark.parametrize("label", ["women", "men"])
def test_builder_and_service_entry_points_agree_on_100_titles(label: str) -> None:
    """The builder calls ``resolve_gender`` per row; the service calls ``resolve_gender_frame``."""
    assert len(_PARITY_TITLES) == 100
    df = pd.DataFrame(
        {
            "prod_name": _PARITY_TITLES,
            "gender": label,
            "product_type_name": ["shirt" if i % 3 == 0 else "kurta" for i in range(100)],
        }
    )
    got = resolve_gender_frame(df)
    want = [
        resolve_gender(n, label, p, ())
        for n, p in zip(df["prod_name"], df["product_type_name"], strict=True)
    ]
    assert got == want
    assert any(d.outcome == CORRECTED for d in got)


def test_gender_kill_switch_default_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(GENDER_FIX_ENV, raising=False)
    assert gender_fix_enabled() is True
    monkeypatch.setenv(GENDER_FIX_ENV, "0")
    assert gender_fix_enabled() is False


# ---------------------------------------------------------------------------
# HybridRetriever: load-time application, kill switches read per search
# ---------------------------------------------------------------------------
_CFG = {"retrieval": {"final_k": 10, "top_k": 10, "rrf_k": 60, "store_diversity": 0.0}}


def _row(aid: str, name: str, ptype: str, gender: str, store: str = "libas") -> dict:
    return {
        "article_id": aid,
        "prod_name": name,
        "display_name": name,
        "detail_desc": "desc",
        "image_url": None,
        "price_inr": 500.0,
        "pdp_handle": None,
        "pdp_live": True,
        "product_type_name": ptype,
        "gender": gender,
        "store": store,
        "facets": {"colour_group_name": "Red", "product_type_name": ptype},
    }


def _retriever(rows: list[dict]) -> HybridRetriever:
    ids = [r["article_id"] for r in rows]
    dense = mock.MagicMock()
    dense.search.return_value = [(a, 1.0 / (i + 1)) for i, a in enumerate(ids)]
    dense.article_ids = ids
    sparse = mock.MagicMock()
    sparse.search.return_value = [(a, 1.0 / (i + 1)) for i, a in enumerate(ids)]
    return HybridRetriever(dense, sparse, pd.DataFrame(rows), _CFG)


ROWS = [
    _row("1", "Straight Suit Set With Dupatta", "dupatta", "women"),
    _row("2", "Banarasi Silk Dupatta", "dupatta", "women"),
    _row("3", "Men's Maroon Kurta", "kurta", "women", "vastramay"),
    _row("4", "Women Black Cotton Dress", "dress", "men", "vastramay"),
]


def test_load_time_correction_is_applied_and_switchable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INCLUDE_NON_PUBLIC_STORES", "1")
    monkeypatch.delenv(RETYPE_ENV, raising=False)
    monkeypatch.delenv(GENDER_FIX_ENV, raising=False)
    r = _retriever(ROWS)
    df = r.catalogue_df
    assert df.loc["1", "product_type_name"] == "suits"
    assert df.loc["1", "facets"]["product_type_name"] == "suits"
    assert df.loc["2", "product_type_name"] == "dupatta"
    assert (df.loc["3", "gender"], df.loc["4", "gender"]) == ("men", "women")

    # corrected label drives the gender pushdown filter
    hits = {h["article_id"]: h for h in r.search("x", filters={"gender": "men"})}
    assert "3" in hits and "4" not in hits and hits["3"]["gender"] == "men"
    hits_t = r.search("x", filters={"product_type_name": "suits"})
    assert [h["article_id"] for h in hits_t] == ["1"]

    # switches are read per search: both off restores the original values everywhere
    monkeypatch.setenv(RETYPE_ENV, "0")
    monkeypatch.setenv(GENDER_FIX_ENV, "0")
    hits_off = {h["article_id"]: h for h in r.search("x", filters={"gender": "men"})}
    assert "4" in hits_off and "3" not in hits_off
    assert r.catalogue_df.loc["1", "product_type_name"] == "dupatta"
    assert r.catalogue_df.loc["1", "facets"]["product_type_name"] == "dupatta"
    assert r.catalogue_df.loc["3", "gender"] == "women"
    assert r.search("x", filters={"product_type_name": "suits"}) == []

    monkeypatch.delenv(RETYPE_ENV)
    monkeypatch.delenv(GENDER_FIX_ENV)
    r.search("x")
    assert r.catalogue_df.loc["1", "product_type_name"] == "suits"
    assert r.catalogue_df.loc["3", "gender"] == "men"


def test_callers_frame_is_never_mutated(monkeypatch: pytest.MonkeyPatch) -> None:
    """The retriever swaps in copies; a second retriever built from the same frame starts pristine."""
    monkeypatch.setenv("INCLUDE_NON_PUBLIC_STORES", "1")
    monkeypatch.delenv(RETYPE_ENV, raising=False)
    df = pd.DataFrame(ROWS)
    ids = list(df["article_id"])
    dense = mock.MagicMock()
    dense.article_ids = ids
    HybridRetriever(dense, mock.MagicMock(), df, _CFG)
    assert df.loc[0, "facets"]["product_type_name"] == "dupatta"
    assert df.loc[0, "product_type_name"] == "dupatta"
    assert df.loc[2, "gender"] == "women"


def test_load_logs_one_json_event_per_pass(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("INCLUDE_NON_PUBLIC_STORES", "1")
    with caplog.at_level(logging.INFO, logger="src.retrieval.hybrid_search"):
        _retriever(ROWS)
    events = {}
    for rec in caplog.records:
        try:
            ev = json.loads(rec.getMessage())
        except ValueError:
            continue
        events[ev.get("event")] = ev
    assert events["hygiene_retype_scan"]["retyped_by_store"] == {"libas": 1}
    g = events["hygiene_gender_scan"]
    assert g["changed"] == 2
    assert g["changed_by_direction"] == {"men->women": 1, "women->men": 1}
    assert g["changed_by_store"] == {"vastramay": 2}


# ---------------------------------------------------------------------------
# Allowlist Amendment 5: voylla rakhi + mug/bottle bundles
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "title",
    [
        "Evil Eye Rakhi And Sipper Bottle Combo For Brother",
        "Elegant Blue Beaded Rakhi And Mug Combo For Brother",
        "Traditional Motifs Men's Colourful Thread Rakhis With Cool Bro Bottle | Voylla",
        "Sterling Silver Cool Bhabhi Bracelet Rakhi With Chumbak Mug | Voylla",
        "White Pearls Beaded And enamelled Bhaiya Bhabhi Rakhi's With The Best Brother Mug",
    ],
)
def test_voylla_rakhi_mug_bottle_bundles_are_vetoed(title: str) -> None:
    v = classify_fashion("Rakhi", title, None, "voylla")
    assert not v.eligible and v.source == "veto"


@pytest.mark.parametrize(
    "title",
    [
        "Evil Eye Thread Rakhi For Brother",
        "Glasses And Controller Kids Thread Rakhi For Kids | Voylla Rakhi",
        "Traditional Motifs Men's Colourful Thread Rakhi | Voylla",
    ],
)
def test_plain_voylla_rakhis_stay_eligible(title: str) -> None:
    assert classify_fashion("Rakhi", title, None, "voylla").eligible


def test_bundle_veto_is_store_scoped() -> None:
    assert classify_fashion(
        "Rakhi", "Evil Eye Rakhi And Sipper Bottle Combo For Brother", None, "someotherstore"
    ).eligible
