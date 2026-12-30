"""Products without a description (docs/ops/first-gated-rollout.md, section 5.4, "Emptied descriptions"). Offline."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

TESTS = Path(__file__).resolve().parent
sys.path[:0] = [str(TESTS), str(TESTS.parent / "scripts" / "ops")]
from test_incremental_build import (  # noqa: E402
    FakeEmbedder,
    feed,
    prepare,
    prod,
    store_rep,
)

from src.refresh import descriptions as ds  # noqa: E402
from src.refresh import incremental as inc  # noqa: E402
from src.refresh import state as st  # noqa: E402


def _prepare(slug: str, products: list[dict]) -> list[dict]:
    """The stand-in filter replay, with the description as the real one stores it."""
    rows = prepare(slug, products)
    return [{**r, "detail_desc": ds.plain(p["body_html"])} for r, p in zip(rows, products, strict=True)]


def _run(products: list[dict], prev: st.IndexState | None = None) -> tuple[inc.BuildResult, FakeEmbedder]:
    emb = FakeEmbedder()
    return inc.build_incremental([feed("a", products)], prev or st.IndexState(), _prepare, emb), emb


def _rows(res: inc.BuildResult) -> dict[str, dict[str, Any]]:
    return {r.article_id: r.row for r in res.state.rows}


@pytest.mark.parametrize("empty", ["", "  ", "<p></p>", "<div><br/>&nbsp;</div>", "\n<p> </p>", None])
def test_a_held_product_keeps_its_description_when_the_store_empties_it(empty: str | None) -> None:
    first, _ = _run([prod(1, desc="<p>Soft cotton &amp; hand block print</p>")])
    res, emb = _run([{**prod(1), "body_html": empty}], first.state)
    row = _rows(res)["1"]
    assert row["detail_desc"] == "Soft cotton & hand block print"
    assert row["description_source"] == "held"
    assert (store_rep(res, "a")["description_held"], store_rep(res, "a")["description_built"]) == (1, 0)
    again, emb = _run([{**prod(1), "body_html": empty}], res.state)  # nothing changed since
    assert _rows(again)["1"] == row and emb.text_calls == []


def test_a_new_product_gets_a_text_from_its_title_type_and_tags() -> None:
    res, _ = _run([prod(1, title="Meera", ptype="Kurta Set", tags=("Cotton", "Festive", "EOSS", "PPCOD"))])
    row = _rows(res)["1"]
    assert row["detail_desc"] == "Meera. Kurta Set. Cotton, Festive."
    assert row["description_source"] == "built"
    rep = store_rep(res, "a")
    assert (rep["description_built"], rep["description_held"], rep["description_left_out"]) == (1, 0, 0)


def test_a_description_of_the_store_is_never_touched_or_flagged() -> None:
    res, _ = _run([prod(1, desc="Own words", tags=("Cotton",))])
    row = _rows(res)["1"]
    assert row["detail_desc"] == "Own words" and "description_source" not in row
    back, _ = _run([prod(1, desc="New words")], _run([prod(1)])[0].state)  # built, then the store wrote one
    assert _rows(back)["1"]["detail_desc"] == "New words" and "description_source" not in _rows(back)["1"]


def test_a_built_text_follows_the_product_and_a_held_one_does_not() -> None:
    built, _ = _run([prod(1, title="Blue Kurta")])
    res, _ = _run([prod(1, title="Red Kurta")], built.state)
    assert _rows(res)["1"]["detail_desc"].startswith("Red Kurta") and _rows(res)["1"]["description_source"] == "built"
    held, _ = _run([prod(1, price="500")], _run([prod(1, desc="Own words")])[0].state)
    res, _ = _run([prod(1, price="400")], held.state)
    assert _rows(res)["1"]["detail_desc"] == "Own words" and _rows(res)["1"]["description_source"] == "held"


def test_a_title_alone_is_enough_only_when_it_names_a_product_type() -> None:
    products = [
        prod(1, title="Oxidised Drop Dangler Earrings", ptype=""),
        prod(2, title="Vintage V", ptype=""),
        prod(3, title="Testing", ptype="Diwali Sale 2024", tags=("Diwali sale 2024", "EOSS")),
        prod(4, title="Tzar", ptype="Shoes"),
    ]
    res, _ = _run(products)
    rows = _rows(res)
    assert set(rows) == {"1", "4"}
    assert rows["1"]["detail_desc"] == "Oxidised Drop Dangler Earrings."
    assert store_rep(res, "a")["description_left_out"] == 2
    assert res.report["left_out_no_description"] == [
        {"store": "a", "article_id": "2", "title": "Vintage V"},
        {"store": "a", "article_id": "3", "title": "Testing"},
    ]
    assert res.report["totals"]["description_left_out"] == 2


def test_a_held_product_is_never_left_out_for_its_title() -> None:
    built, _ = _run([prod(1, title="Tzar", ptype="Shoes")])
    res, _ = _run([prod(1, title="Tzar", ptype="")], built.state)
    assert _rows(res)["1"]["detail_desc"] == "Tzar. Shoes."


@pytest.mark.parametrize(
    "tag",
    [
        "Diwali sale", "Diwali sale 2024", "EOSS", "EOSS_2025", "Clearance", "Summer Clearance", "BUY2@50%",
        "Flat 1799", "Flat 20% Off", "Up to ₹1000 off", "Pay Day Deals", "Deal Zone", "Lowest Prices ever",
        "Black_Friday_Sale", "midnightsale", "Discount_40-50%", "Under ₹999 Store", "Buy 2 Get 1 Free",
        "PPCOD", "12%_pgst", "GSTIN:09AAJCP7896B1ZW", "HSN-490900", "Make To Order", "Custom_made",
        "no_return_only_exchange", "quickreturns", "Instock", "Few Left", "W26_Lot 5", "17025", "ML02-2624T",
        "NEW ARRIVALS", "New Arrivals Men W26", "Bestsellers", "BEST SELLER", "trending", "All", "Active Products",
        "update trigger", "exclude collection", "colorHide_7", "product-hide", "hf_hide", "show_checkout_text",
        "filter_Leggings", "globo-product-options", "option-badges_New", "Mens_KurtaSets_Chart",
        "sizechart_womens-page-chart", "Mens_ShopAll", "Shop Women", "boho bags online", "onlineshopping",
        "buy boho bags", "Mens_Active", "product-Groups_Charms_Collection", "Fresh Article", "Old Season", "U/G",
        "Extra 20% on Fast Movers", "option-badges_Fast Movers", "FLAT PRICE", "BFS", "gift card sale",
    ],
)  # fmt: skip
def test_sale_and_logistics_tags_are_dropped(tag: str) -> None:
    assert ds.useful_labels([tag]) == []


@pytest.mark.parametrize(
    ("tag", "kept"),
    [
        ("traditional", "traditional"), ("SOUTH INDIAN", "SOUTH INDIAN"), ("#punjabijutti", "punjabijutti"),
        ("PURE KEMP BRASS", "PURE KEMP BRASS"), ("Winter Wear", "Winter Wear"), ("Boys_KurtaSet", "Boys KurtaSet"),
        ("Material_COTTON", "Material COTTON"), ("CUSHIONEDKOLHAPURIS", "CUSHIONEDKOLHAPURIS"), ("Rakhi", "Rakhi"),
        ("Offwhite", "Offwhite"), ("Off Shoulder", "Off Shoulder"), ("Ballerina", "Ballerina"), ("wholesome", "wholesome"),
        ("Allover print", "Allover print"), ("Flat Sandals", "Flat Sandals"), ("Slip On", "Slip On"),
    ],
)  # fmt: skip
def test_tags_about_the_product_are_kept(tag: str, kept: str) -> None:
    assert ds.useful_labels([tag]) == [kept]


def test_labels_are_split_deduplicated_and_limited() -> None:
    assert ds.useful_labels(["LADIES; CARDIGAN", "ladies", "Kaleera | Bridal Kaleera"]) == [
        "LADIES", "CARDIGAN", "Kaleera", "Bridal Kaleera",
    ]  # fmt: skip
    many = [f"tag{'a' * i}" for i in range(1, 60)]
    assert len(ds.useful_labels(many)) == ds.MAX_LABELS
    assert ds.useful_labels(["Global Republic", "GLOBAL REPUBLICMENS", "Cotton"], vendor="Global Republic") == ["Cotton"]


def test_a_tag_cannot_inject_markup() -> None:
    res, _ = _run([prod(1, title="A < B Kurta", tags=("<script>x</script>", "Cotton"))])
    assert _rows(res)["1"]["detail_desc"].startswith("A < B Kurta. Kurta.")
    assert "script>" not in _rows(res)["1"]["detail_desc"]


def test_the_real_filters_keep_the_flagged_rows_and_still_drop_what_is_not_fashion() -> None:
    pytest.importorskip("faiss")
    import incremental_build as ib

    real = ib.make_prepare(ib.load_brands(["voylla"]))
    products = [
        prod(1, title="Gold Tone Choker", ptype="Necklace", tags=("traditional", "EOSS")),
        prod(2, title="Diwali Gift Card", ptype="Gift Cards"),
    ]
    res = inc.build_incremental([feed("voylla", products)], st.IndexState(), real, FakeEmbedder())
    rows = _rows(res)
    assert set(rows) == {"1"}
    assert rows["1"]["detail_desc"] == "Gold Tone Choker. Necklace. traditional."
    assert rows["1"]["description_source"] == "built" and "traditional" in rows["1"]["search_text"]
    assert store_rep(res, "voylla")["description_built"] == 1  # rows in the index, not attempts
