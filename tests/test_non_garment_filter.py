"""Query-time non-garment filter (boxes, trunks, organisers, gift cards): pre-registered in
docs/search-non-garment-filter.md. Hermetic: plain dicts / tiny frames, no retriever, no network.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.agents import search_postprocess as pp
from src.catalogue.hygiene import (
    NON_FASHION_FILTER_ENV,
    is_non_fashion_item,
    non_fashion_filter_enabled,
    non_fashion_mask,
)

REPO = Path(__file__).resolve().parents[1]

# The two rows of the 2026-11-30 prod incident, verbatim (store ishhaara, product_type lehenga).
INCIDENT = [
    ("lehenga", "Trousseau Trunk Or Lehenga Box", 18000.0),
    ("lehenga", "Brocade Lehenga Box", 21200.0),
]

# A2 recall corpus: the incident titles + invented realistic non-garment listings.
NON_GARMENTS: list[tuple[str, str]] = [
    ("lehenga", "Trousseau Trunk Or Lehenga Box"),
    ("lehenga", "Brocade Lehenga Box"),
    ("Fashion", "Velvet Embroidered Bangle Box"),
    ("Fashion", "Mini Trunk Box With Pearl String"),
    ("saree", "Single Saree Organiser"),
    ("Fashion", "Bridal Chooda Box"),
    ("Fashion", "Shagun Cash Box"),
    ("Fashion", "Wedding Gift Shagun Cash Box"),
    ("Gift Card", "Happy Birthday : Gift Card"),
    ("Fashion", "Anniversary Day E-Gift Card"),
    ("Covers", "Set of 2: Ikat Cotton Cushion Covers"),
    ("Others", "Divine Majestic Lord Shiva Idol"),
    ("Perfumes", "Aromatic Woody Perfume, 50 Ml"),
    ("Face Serum", "Kumkumadi Face Serum with Saffron - 20ml"),
    ("Jute basket", "Grey and White Cotton Jute Basket"),
    ("Décor", "Macrame Wall Hanging with Tassels"),
    ("Fashion", "Jewellery Organizer"),
    ("lehenga", "Jumbo Lehanga Organizer"),
    ("Fashion", "Ishhaara Gift Box Size 2"),
    ("Fashion", "Floral Haldi Platter"),
    ("Fashion", "Watch Box"),
    ("shirt", "Shirt And Kurta Organiser"),
    ("Perfumes", "EARTH"),  # decided by the product type alone (title carries no noun)
    ("Idols", "Lakshmi Ganesh Saraswati Patra"),
]

# A1 hard negatives: real garment / accessory titles carrying risk tokens (catalogue, 2026-11).
GARMENTS: list[tuple[str, str]] = [
    ("shirt", "100% Cotton Box Fit Embroidered Shirt"),
    ("shirt", "Beige Box Fit Linen Blend Shirt"),
    ("top", "Biba Women White Printed Boxy Crop Top"),
    ("dress", "Ailsa|Linen Boxy Fit Classic Shirt Dress"),
    ("top", "Beige Box Pleated Top & Culottes Set"),
    ("outerwear", "Black Colorblocked Box Fit Coat"),
    ("Pullover", "Black Viscose Boxy Fit Crop Pullover"),
    ("knitwear", "Ayla Hoodie|Cotton Cropped Boxy Pink Hoodie"),
    ("shirt", "Black Tie-Dye Boxy Shirt 100% Cotton"),
    ("swimwear", "Men Navy Swim Trunks"),
    ("swimwear", "Cotton Printed Trunks"),
    ("kurta", "Yellow Haldi Kurta Set"),
    ("lehenga", "Bandhini lehenga with ghungroo, sequin and gota embellishment"),
    ("lehenga", "Red Bridal Lehenga Choli"),
    ("saree", "Maroon Kanjivaram Silk Saree"),
    ("sherwani", "Ivory Gift Of Love Sherwani"),
    ("dress", "Bottle Green Kundan Work Dress"),
    ("kurta", "Cover Up Cotton Kurta"),
    ("top", "Scrub Blue Cotton Top"),
    ("trousers", "Storage Grey Chino Trousers"),
    ("dupatta", "Gift Pink Banarasi Dupatta"),
    ("bag", "Beige Embroided Box Clutch"),
    ("bag", "Beige Brocade Box Clutch with Sling (8 X 2 X 4.5)"),
    # Amendment 1: verifier-found false positives, a bag-typed row wins over a box/basket head.
    ("bag", "White Zardozi Clutch Box"),
    ("bag", "Half Basket with Lid – Nautical Compact Tote"),
    ("bag", "Black & White Half Basket with Lid – Monochrome Modern Tote"),
    ("bag", "Trendy Picnic Half Basket with Lid – Chic Outdoor Tote"),
]

# The bag exception must not open a hole: packaging nouns and non-box heads typed bag stay dropped.
STILL_NON_GARMENTS_TYPED_BAG: list[tuple[str, str]] = [
    ("bag", "Saree Organiser"),
    ("bag", "Bridal Trousseau Trunk Box"),
    ("bag", "Birthday Gift Card"),
    ("bag", "Aromatic Woody Perfume, 50 Ml"),
]

# Amendment 3 recall: box variants where the container noun is followed by colour/size/material
# words (the head-noun rule used to read "Box" as a modifier there). First four are catalogue rows
# verbatim (ishhaara), the rest are invented realistic variants.
BOX_VARIANTS: list[tuple[str, str]] = [
    ("lehenga", "Lehenga Box Velvet Maroon"),  # the live incident, 2026-12-01
    ("Fashion", "Ishhaara Gift Box - Large"),
    ("Fashion", "Ishhaara Gift Box - Small"),
    ("Fashion", "Packing Tray For Lehangas"),
    ("Fashion", "Jewelry Organizer Case For Easy Travelling"),
    ("saree", "Saree Box Maroon"),
    ("lehenga", "Lehenga Box Brocade Gold"),
    ("lehenga", "Bridal Lehenga Box Velvet Red Large"),
    ("Fashion", "Bangle Box Velvet Red Large"),
    ("Fashion", "Gift Box - Medium"),
    ("Fashion", "Jewellery Box Brocade"),
    ("Fashion", "Lehenga Trunk Box Golden"),
    ("lehenga", "Trousseau Box Navy Blue"),
    ("saree", "Saree Box Silk Ivory"),
    ("kurta", "Kurta Box Wooden Brown"),
    ("Fashion", "Chooda Box Satin Pink Mini"),
    ("Fashion", "Wedding Gift Box Cream XL"),
    ("Fashion", "Packing Tray Velvet Black"),
    ("Fashion", "Cosmetic Organizer Case"),
]

# Amendment 3 keep list: box/trunk/tray words that are part of a garment, jewellery or bag title,
# and colour words after a non-box non-fashion noun ("Bottle Green") must not start a flag.
KEEP_AFTER_AMENDMENT_3: list[tuple[str, str]] = [
    ("kurta", "Kurta Set Bottle Green"),
    ("kurta", "Anarkali Set Cushion Cover Red"),
    ("top", "Cloud Box Pleated Korean Pant"),
    ("skirt", "Denim Box-Pleated Mini Skirt"),
    ("kurta", "GEOMETRIC BOX PRINT KURTA"),
    ("tunic", "Cara Floral Chintz Box Plated Tunic"),
    ("shirt", "Men's Blue And White Check Box Printed Short Sleeve Shirt"),
    ("Fashion", "Jacquard Printed Box Sling"),
    ("Fashion", "Pink Solid Party Box Clutches With Attractive Brass Handle"),
    ("bag", "Drop Box Clutch Bag"),
    ("necklace", "Simple Rose gold Box Necklace with earrings"),
    ("ANKLETS", "Simple Ghungroo Box Anklets"),
    ("Accessories", "Black Octagon Pendant Box Chain"),
    ("Bangles", "Box Shaped Pearl Studded Meenakari Bangle"),
    ("Box Sets", "Sparkling Essentials Green Round Cut Zircon Box Set"),
    ("Achkan", "THE GILDED TROUSSEAU ACHKAN"),
    ("Necklace", "Kundan Pendant Trunk Necklace Set"),
    ("swimwear", "Men Trunks"),
    # titles where the style word after "Box" is the ONLY thing following it: must stay garments
    ("shirt", "Cotton Box Fit"),
    ("top", "Maroon Box Pleated"),
    ("kurta", "Geometric Box Print"),
    ("top", "Linen Box Printed"),
    ("jewellery", "Gold Box Shaped"),
    ("shirt", "Black Box Fit Shirt Maroon"),
    ("top", "Maroon Boxy Fit Velvet Top"),
    ("dress", "Navy Tray Print Velvet Dress"),
    ("kurta", "Men's Green Digital Print Kurta Rakhi Gift Box for Brother | Includes Rakhi"),
]


def _it(aid: str, store: str, title: str, ptype: str = "lehenga", price: float = 5000.0) -> dict:
    return {
        "article_id": aid, "store": store, "prod_name": title, "display_name": title,
        "price_inr": price, "gender": "women", "colour": "Red", "image_url": f"u/{aid}",
        "product_type": ptype,
    }


def _ids(items: list[dict]) -> list[str]:
    return [i["article_id"] for i in items]


class TestClassifier:
    @pytest.mark.parametrize(("ptype", "title"), NON_GARMENTS)
    def test_non_garment_recall(self, ptype: str, title: str) -> None:
        assert is_non_fashion_item(ptype, title), (ptype, title)

    @pytest.mark.parametrize(("ptype", "title"), GARMENTS)
    def test_garment_not_flagged(self, ptype: str, title: str) -> None:
        assert not is_non_fashion_item(ptype, title), (ptype, title)

    @pytest.mark.parametrize(("ptype", "title"), BOX_VARIANTS)
    def test_box_variants_with_descriptor_tail_are_flagged(self, ptype: str, title: str) -> None:
        assert is_non_fashion_item(ptype, title), (ptype, title)

    @pytest.mark.parametrize(("ptype", "title"), KEEP_AFTER_AMENDMENT_3)
    def test_amendment_3_keeps_garments_jewellery_bags(self, ptype: str, title: str) -> None:
        assert not is_non_fashion_item(ptype, title), (ptype, title)

    def test_recall_corpus_meets_amendment_3_size(self) -> None:
        corpus = {t for _, t in NON_GARMENTS} | {t for _, t in BOX_VARIANTS}
        assert len(corpus) >= 40

    @pytest.mark.parametrize(("ptype", "title"), STILL_NON_GARMENTS_TYPED_BAG)
    def test_bag_exception_is_narrow(self, ptype: str, title: str) -> None:
        assert is_non_fashion_item(ptype, title), (ptype, title)

    def test_corpus_sizes_meet_pre_registration(self) -> None:
        assert len(NON_GARMENTS) >= 17  # two incident titles + >= 15 invented
        assert len(GARMENTS) >= 20

    def test_null_safe(self) -> None:
        assert not is_non_fashion_item(None, None)
        assert not is_non_fashion_item(float("nan"), float("nan"))

    def test_checked_in_chip_pools_flag_only_the_incident_titles(self) -> None:
        flagged: set[str] = set()
        total = 0
        for p in sorted((REPO / "evals" / "fixtures" / "rerank_chip_pools").glob("chip*.json")):
            for it in json.loads(p.read_text(encoding="utf-8"))["items"]:
                total += 1
                if is_non_fashion_item(it.get("product_type"), it.get("prod_name")):
                    flagged.add(it["prod_name"])
        assert total > 100
        # chip07 holds the two 2026-11-30 rows and, since Amendment 3, the 2026-12-01 row
        assert flagged == {t for _, t, _ in INCIDENT} | {"Lehenga Box Velvet Maroon"}


class TestMask:
    def test_derived_when_no_category_column(self) -> None:
        df = pd.DataFrame(
            {
                "prod_name": ["Brocade Lehenga Box", "Red Bridal Lehenga Choli", None],
                "product_type_name": ["lehenga", "lehenga", None],
            }
        )
        assert non_fashion_mask(df).tolist() == [True, False, False]

    def test_category_column_wins_when_present(self) -> None:
        df = pd.DataFrame(
            {"prod_name": ["x", "y"], "category": ["non_fashion", "garment"]}
        )
        assert non_fashion_mask(df).tolist() == [True, False]


class TestKillSwitch:
    def test_default_on_and_off_values(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(NON_FASHION_FILTER_ENV, raising=False)
        assert non_fashion_filter_enabled()
        for v in ("0", "false", "OFF", "no"):
            monkeypatch.setenv(NON_FASHION_FILTER_ENV, v)
            assert not non_fashion_filter_enabled()


class TestSelectResults:
    def _sangeet_pool(self) -> list[dict]:
        """Top-5 of the incident: two boxes among the first five, real lehengas deeper."""
        pool = [
            _it("g1", "5-elements", "Mustard Sangeet Lehenga"),
            _it("b1", "ishhaara", INCIDENT[0][1], price=INCIDENT[0][2]),
            _it("g2", "tjori", "Pink Mirror Work Lehenga"),
            _it("b2", "ishhaara", INCIDENT[1][1], price=INCIDENT[1][2]),
            _it("g3", "5-elements", "Teal Embroidered Lehenga Set"),
        ]
        pool += [_it(f"d{i}", f"store{i}", f"Designer Lehenga Look {i}") for i in range(6)]
        return pool

    def test_incident_regression_no_boxes_and_five_cards(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(NON_FASHION_FILTER_ENV, raising=False)
        out, rep = pp.select_results(self._sangeet_pool(), 5)
        titles = [i["prod_name"] for i in out]
        assert not any("Box" in t or "Trunk" in t for t in titles)
        assert len(out) == 5  # refilled from deeper candidates (>= 4 required)
        assert rep["removed"]["non_fashion"] == 2
        assert rep["non_fashion_stores"] == {"ishhaara": 2}
        assert _ids(out)[:3] == ["g1", "g2", "g3"]  # garments keep their rank order

    def test_live_incident_2026_12_01_velvet_maroon_box_is_dropped_and_refilled(self) -> None:
        pool = [
            _it("g1", "5-elements", "Mustard Sangeet Lehenga"),
            _it("b3", "ishhaara", "Lehenga Box Velvet Maroon", price=14250.0),
            _it("g2", "tjori", "Pink Mirror Work Lehenga"),
        ] + [_it(f"d{i}", f"store{i}", f"Designer Lehenga Look {i}") for i in range(4)]
        out, rep = pp.select_results(pool, 5)
        assert "b3" not in _ids(out)
        assert len(out) == 5
        assert rep["removed"]["non_fashion"] == 1

    def test_boxes_do_not_consume_the_store_cap(self) -> None:
        pool = [_it("b1", "ishhaara", INCIDENT[0][1]), _it("b2", "ishhaara", INCIDENT[1][1])]
        pool += [_it(f"l{i}", "ishhaara", f"Ishhaara Velvet Lehenga {i}") for i in range(3)]
        out, _ = pp.select_results(pool, 5)
        assert _ids(out) == ["l0", "l1", "l2"]  # 3 real ishhaara lehengas, cap 3 intact

    def test_kill_switch_restores_old_behaviour(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(NON_FASHION_FILTER_ENV, "0")
        out, rep = pp.select_results(self._sangeet_pool(), 5)
        assert {"b1", "b2"} <= set(_ids(out))
        assert "non_fashion" not in rep["removed"]

    def test_garment_only_pool_is_unchanged(self) -> None:
        pool = [_it(f"x{i}", f"s{i}", f"Box Fit Cotton Shirt {i}", "shirt") for i in range(5)]
        out, rep = pp.select_results(pool, 5)
        assert _ids(out) == _ids(pool)
        assert rep["removed"] == {}
        assert rep["non_fashion_stores"] == {}

    def test_gender_interleave_path_also_filters(self) -> None:
        pool = self._sangeet_pool()
        pool[1]["gender"] = "men"
        out, _ = pp.select_results(pool, 5, interleave_genders=True)
        assert "b1" not in _ids(out) and "b2" not in _ids(out)


class _StubDense:
    def __init__(self, ids: list[str]) -> None:
        self.article_ids = ids
        self._ids = ids

    def search(self, query: str, top_k: int, params: object = None) -> list[tuple[str, float]]:
        return [(a, 1.0) for a in self._ids]  # ignores the selector: the post-fetch guard must hold


class _StubSparse:
    def __init__(self, ids: list[str]) -> None:
        self._ids = ids
        self.allowed: object = "unset"

    def search(self, query: str, top_k: int, allowed_ids: object = None) -> list[tuple[str, float]]:
        self.allowed = allowed_ids
        return [(a, 1.0) for a in self._ids]


class TestRetriever:
    def _retriever(self) -> tuple[object, _StubSparse]:
        from src.retrieval.hybrid_search import HybridRetriever

        rows = [
            ("1", "Red Bridal Lehenga Choli", "lehenga", "tjori"),
            ("2", "Trousseau Trunk Or Lehenga Box", "lehenga", "ishhaara"),
            ("3", "Blue Sangeet Lehenga Set", "lehenga", "5-elements"),
            ("4", "Brocade Lehenga Box", "lehenga", "ishhaara"),
        ]
        df = pd.DataFrame(
            {
                "article_id": [r[0] for r in rows],
                "prod_name": [r[1] for r in rows],
                "display_name": [r[1] for r in rows],
                "product_type_name": [r[2] for r in rows],
                "store": [r[3] for r in rows],
                "gender": "women",
                "detail_desc": "",
                "price_inr": 9000.0,
                "facets": [{"product_type_name": r[2]} for r in rows],
            }
        )
        ids = [r[0] for r in rows]
        sparse = _StubSparse(ids)
        cfg = {"retrieval": {"top_k": 10, "rrf_k": 60, "final_k": 10}}
        return HybridRetriever(_StubDense(ids), sparse, df, cfg), sparse  # type: ignore[arg-type]

    def test_search_never_returns_boxes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("INCLUDE_NON_PUBLIC_STORES", "1")
        monkeypatch.delenv(NON_FASHION_FILTER_ENV, raising=False)
        retriever, sparse = self._retriever()
        got = retriever.search("lehenga for sangeet", top_k=10)  # type: ignore[attr-defined]
        assert sorted(i["article_id"] for i in got) == ["1", "3"]
        assert sorted(str(a) for a in sparse.allowed) == ["1", "3"]  # pushed into the fetch

    def test_kill_switch_returns_boxes_again(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("INCLUDE_NON_PUBLIC_STORES", "1")
        monkeypatch.setenv(NON_FASHION_FILTER_ENV, "0")
        retriever, _ = self._retriever()
        got = retriever.search("lehenga for sangeet", top_k=10)  # type: ignore[attr-defined]
        assert {"2", "4"} <= {i["article_id"] for i in got}
