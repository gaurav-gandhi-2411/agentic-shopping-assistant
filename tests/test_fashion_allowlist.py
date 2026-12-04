"""Query-time fashion ALLOWLIST (docs/fashion-allowlist.md). Hermetic: plain strings / tiny frames,
no index, no network. Unknown or non-fashion = excluded; the kill switch NON_FASHION_FILTER=0
disables the allowlist at both call sites.
"""
from __future__ import annotations

import time

import pandas as pd
import pytest

from src.agents import search_postprocess as pp
from src.catalogue import fashion_allowlist as fa
from src.catalogue.fashion_allowlist import (
    classify_fashion,
    fashion_mask,
    is_fashion_item,
    load_allowlist,
)
from src.catalogue.hygiene import NON_FASHION_FILTER_ENV

# (product_type, title): the three prod incident rows verbatim, then hampers, phone cases, gift
# cards and other things nobody listed in a denylist.
INCIDENT_ROWS = [
    ("lehenga", "Lehenga Box Velvet Maroon"),
    ("lehenga", "Trousseau Trunk Or Lehenga Box"),
    ("lehenga", "Brocade Lehenga Box"),
]
HAMPER_ROWS = [
    ("Gift Hamper", "Bloom & Glow Gift Hamper"),  # voylla, merchant-typed hamper
    ("Rakhi Gift Hamper", "Bond of Love Bhaiya Bhabhi Rakhi Gift Hamper"),
    ("Hampers", "Mortantra X Zivame Bridal Hamper Box A"),
    ("GIFTABLES", "Rosegold Mirror Jewellery Box with Suede"),
    ("Fashion", "Customized Floral Hamper"),  # generic type, title says hamper
    ("necklace", "Valentine Hamper With Silver Ring"),  # wrong merchant type, hamper title
]
NON_FASHION_ROWS = [
    ("Fashion", "Gold Flower Beaded Phone Case"),
    ("Fashion", "Silver Handmade Wedding Phone Case With Pearl Hangings"),
    ("Gift Card", "Happy Birthday : Gift Card"),
    ("Fashion", "Anniversary Day E-Gift Card"),
    ("Fashion", "Gift Of Love Fridge Magnets"),
    ("Fashion", "Gift Of Love Mixed Rose Bouquet"),
    ("Fashion", "Customised Travel Kit"),
    ("Covers", "Set of 2: Ikat Cotton Cushion Covers"),
    ("Perfumes", "Aromatic Woody Perfume, 50 Ml"),
    ("Others", "Gift of Light Tealight Holder"),
    ("Fashion", "Envelopes With Printed Cards"),
]
# garments, footwear, jewellery, wearable accessories; includes every risk-token title the keyword
# filter had to be taught one at a time ("Box Pleated", "Boxy", "Box Clutch", "Swim Trunks").
POSITIVES = [
    ("top", "Beige Box Pleated Top & Culottes Set"),
    ("top", "Biba Women White Printed Boxy Crop Top"),
    ("shirt", "100% Cotton Box Fit Embroidered Shirt"),
    ("bag", "Beige Embroided Box Clutch"),
    ("bag", "Beige Brocade Box Clutch with Sling (8 X 2 X 4.5)"),
    ("bag", "White Zardozi Clutch Box"),
    ("Fashion", "Jacquard Printed Box Sling"),
    ("swimwear", "Men Navy Swim Trunks"),
    ("lehenga", "Red Bridal Lehenga Choli"),
    ("saree", "Maroon Kanjivaram Silk Saree"),
    ("kurta", "Yellow Haldi Kurta Set"),
    ("dupatta", "Gift Pink Banarasi Dupatta"),
    ("stole", "Pink Faux Fur Stole"),
    ("belts", "Green Buckle Reversible Webbing Belt"),
    ("necklace", "Kundan Pendant Trunk Necklace Set"),
    ("jewellery", "Stunnig Brooch Pin"),
    ("earrings", "Priyaasi Gold Plated Crystal Drop Earrings"),
    ("footwear", "Block Heel Sandals Gold"),
    ("jutti", "MLS Brocade Jutti"),
    ("Box Sets", "Sparkling Essentials Green Round Cut Zircon Box Set"),
    ("potli", "Ruhaniya Potli"),
    ("Fashion", "Antique Gold Mirror Gota Work Paranda"),  # generic type, extra noun
    ("Fashion", "Embroidered Cream Baseball Cap"),  # generic type, lexicon noun
]


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(NON_FASHION_FILTER_ENV, raising=False)


class TestIncidentsAndNegatives:
    @pytest.mark.parametrize(("ptype", "title"), INCIDENT_ROWS)
    def test_incident_boxes_typed_lehenga_are_excluded_by_the_title_veto(
        self, ptype: str, title: str
    ) -> None:
        v = classify_fashion(ptype, title)
        assert not v.eligible
        assert v.source == "veto"

    @pytest.mark.parametrize(("ptype", "title"), HAMPER_ROWS)
    def test_hampers_are_excluded(self, ptype: str, title: str) -> None:
        assert not is_fashion_item(ptype, title), (ptype, title)

    @pytest.mark.parametrize(("ptype", "title"), NON_FASHION_ROWS)
    def test_phone_cases_gift_cards_and_other_non_fashion_are_excluded(
        self, ptype: str, title: str
    ) -> None:
        assert not is_fashion_item(ptype, title), (ptype, title)

    def test_merchant_hamper_type_is_excluded_by_type_not_by_title(self) -> None:
        v = classify_fashion("hampers", "Mortantra X Zivame Bridal Hamper Box A")
        assert (v.source, v.type_status) == ("type", "excluded")
        assert "hamper" in v.reason


class TestPositives:
    @pytest.mark.parametrize(("ptype", "title"), POSITIVES)
    def test_fashion_items_stay_eligible(self, ptype: str, title: str) -> None:
        v = classify_fashion(ptype, title)
        assert v.eligible, (ptype, title, v)
        assert v.fashion_class in fa.FASHION_CLASSES

    def test_classes_follow_the_merchant_type(self) -> None:
        assert classify_fashion("kurta", "Red Kurta").fashion_class == "garment"
        assert classify_fashion("jutti", "Gold Jutti").fashion_class == "footwear"
        assert classify_fashion("earrings", "Gold Earrings").fashion_class == "jewellery"
        assert classify_fashion("stole", "Pink Stole").fashion_class == "accessory"

    def test_bag_typed_box_head_is_still_a_bag_but_packaging_words_are_not(self) -> None:
        assert is_fashion_item("bag", "Half Basket with Lid - Nautical Compact Tote")
        assert not is_fashion_item("bag", "Saree Organiser")
        assert not is_fashion_item("bag", "Bridal Trousseau Trunk Box")


class TestFailClosed:
    def test_unknown_product_type_with_no_fashion_noun_is_excluded(self) -> None:
        v = classify_fashion("zzz new feed type", "Aristocrat Adorn")
        assert not v.eligible
        assert (v.source, v.type_status) == ("none", "unknown")

    def test_unknown_product_type_with_non_fashion_noun_is_excluded(self) -> None:
        assert not is_fashion_item("zzz new feed type", "Cotton Phone Case")
        assert not is_fashion_item("zzz new feed type", "Velvet Bangle Box")

    def test_unknown_product_type_falls_to_the_title_noun(self) -> None:
        v = classify_fashion("zzz new feed type", "Red Cotton Kurta Set")
        assert v.eligible and v.source == "title" and v.type_status == "unknown"
        assert v.fashion_class == "garment"

    def test_generic_type_and_missing_everything(self) -> None:
        assert classify_fashion("Fashion", "Green Silk Saree").type_status == "generic"
        assert not is_fashion_item("Fashion", "")
        assert not is_fashion_item(None, None)
        assert not is_fashion_item(float("nan"), float("nan"))

    def test_extra_nouns_never_override_a_non_fashion_head(self) -> None:
        assert not is_fashion_item("Fashion", "Gift Hamper With Hoop Earrings Box")

    def test_unmapped_key_chains_type_defers_to_title(self) -> None:
        assert is_fashion_item("key chains", "Flow Tide Velora Dangle Earrings")
        assert not is_fashion_item("key chains", "Cute Panda Key Holder")


class TestStoreContext:
    """Amendment 1: data-declared store defaults (generic type only) and store-only nouns."""

    @pytest.mark.parametrize(
        ("store", "ptype", "title", "cls"),
        [
            ("chappers", "Fashion", "Rana - Brown", "footwear"),
            ("chappers", "Fashion", "Corkies Romeo - Men", "footwear"),
            ("irasoles", "Fashion", "Chevron Silver", "footwear"),
            ("5-elements", "Bandhini", "Malini Black (Bandhini)", "garment"),
            ("5-elements", "Clothing", "Leila Pink", "garment"),
            ("5-elements", "Combo", "Paonne Gold (Combo)", "accessory"),
            ("globalrepublic", "Sets", "Black Velvet-Lined Winter Set", "garment"),
            ("vastramay", "Clothing Set", "Girl's Red Cotton Clothing Set With Kalamkari Print", "garment"),
            ("daivik", "Bridal Collection s", "Simple Flower Pearl Combo", "jewellery"),
            ("blissclub", "Fashion", "The Cloud Tracks", "garment"),
        ],
    )
    def test_store_default_admits_a_generic_typed_row_no_noun_placed(
        self, store: str, ptype: str, title: str, cls: str
    ) -> None:
        v = classify_fashion(ptype, title, store=store)
        assert v.eligible and v.source == "store" and v.fashion_class == cls, v

    def test_without_the_store_the_same_rows_stay_excluded(self) -> None:
        assert not is_fashion_item("Fashion", "Rana - Brown")
        assert not is_fashion_item("Fashion", "Rana - Brown", store="ishhaara")
        assert not is_fashion_item("Fashion", "Rana - Brown", store="CHAPPERS-OTHER")

    def test_store_default_never_overrides_a_non_fashion_title_noun(self) -> None:
        for title in ("Gift Card", "Rana Phone Case", "Rana Gift Hamper", "Rana Box"):
            assert not is_fashion_item("Fashion", title, store="chappers"), title

    def test_store_default_applies_only_to_the_declared_generic_type(self) -> None:
        # "Others" is generic but not declared for chappers; an unknown type is not generic at all
        assert not is_fashion_item("Others", "Rana - Brown", store="chappers")
        assert not is_fashion_item("zzz new feed type", "Rana - Brown", store="chappers")
        assert not is_fashion_item("Fashion", "Rana - Brown", store="irasoles-x")

    def test_a_default_on_a_non_generic_type_is_rejected(self) -> None:
        raw = {
            "version": 1,
            "fashion_types": {"garment": ["kurta"]},
            "generic_types": ["fashion"],
            "excluded_types": {},
            "title_fallback": {"fashion_categories": [], "excluded_groups": []},
            "tag_rules": {},
            "store_type_defaults": {"s": {"kurta": "footwear"}},
        }
        with pytest.raises(ValueError, match="non-generic"):
            fa._build(raw)

    @pytest.mark.parametrize(
        "title",
        [
            "Springtime Serenade Set",
            "Rajwada Regal Ruby Set",
            "Moissanite Kundan Wedding Set",
            "Shell Pearls With 3 Diamond Balls",  # Amendment 3 (panel-found)
            "Antique Premium Finish Brass Metal Kundan Stone With Agate Beads",
        ],
    )
    def test_ishhaara_sets_are_jewellery_only_for_ishhaara(self, title: str) -> None:
        assert classify_fashion("Fashion", title, store="ishhaara").fashion_class == "jewellery"
        assert not is_fashion_item("Fashion", title, store="rathore")

    def test_ishhaara_pearl_cues_never_beat_a_veto_word(self) -> None:
        assert not is_fashion_item("Fashion", "Pearls Gift Hamper", store="ishhaara")
        assert not is_fashion_item("Fashion", "Pearl Studded Phone Case", store="ishhaara")
        assert not is_fashion_item("Fashion", "Round Heart Metal Pearl Buttons", store="ishhaara")

    def test_rathore_classic_set_is_a_garment_but_buttons_sets_are_not(self) -> None:
        v = classify_fashion("Fashion", "ASH GREY CLASSIC SET", store="rathore")
        assert v.eligible and v.fashion_class == "garment"
        assert not is_fashion_item("Fashion", "CLASSIC HERITAGE BUTTONS SET", store="rathore")
        assert not is_fashion_item("Fashion", "ASH GREY CLASSIC SET", store="voylla")

    @pytest.mark.parametrize(
        ("ptype", "title"),
        [
            ("Fashion", "Navtaran Malas"),
            ("Fashion", "Noor Maang"),
            ("Fashion", "Matte Finish Kemp Green Waist Band"),
            ("Fashion", "Everyday Gold Bling Stack Band"),
            ("Fashion", "Traditional Heritage Antique Hath Panja"),
            ("Fashion", "Bridal Red And Green Stone Jadau Necklac"),
            ("Fashion", "Hammered Stainless Steel Rubber Band"),  # hair tie (description: for hair)
        ],
    )
    def test_observed_real_fashion_titles_are_admitted(self, ptype: str, title: str) -> None:
        assert is_fashion_item(ptype, title, store="ishhaara"), title

    @pytest.mark.parametrize(
        "title",
        [
            "Royal Hand Crafted Groom Katar",  # ceremonial dagger prop, not worn
            "SCARLET BLOOM ENAMELED BUTTONS SET",  # sherwani buttons = trim
            "Banarasi Bridal Kit",
            "Sahi Chithi Palki",
            "Kumkum Stick Applicator",
            "Customised Travel Kit",
            "Envelopes With Printed Cards",
            "Gratitude Letters",
            "Indian South Hindu Wedding Lotus Garlands",
            "Hand Crafted Multicolor Phone Back Case",
        ],
    )
    def test_observed_non_fashion_titles_stay_excluded_even_in_a_jewellery_store(
        self, title: str
    ) -> None:
        assert not is_fashion_item("Fashion", title, store="ishhaara"), title
        assert not is_fashion_item("Fashion", title, store="rathore"), title

    def test_diwali_sale_other_essentials_stays_excluded(self) -> None:
        assert not is_fashion_item("Diwali Sale 2025", "Diwali Sale Other Essentials D25801", store="daivik")

    def test_mask_and_select_results_pass_the_store(self) -> None:
        df = pd.DataFrame(
            {
                "prod_name": ["Rana - Brown", "Rana - Brown"],
                "product_type_name": ["Fashion", "Fashion"],
                "store": ["chappers", "ishhaara"],
            }
        )
        assert fashion_mask(df).tolist() == [True, False]
        pool = [
            {"article_id": "a", "store": "chappers", "prod_name": "Rana - Brown", "price_inr": 900.0,
             "gender": "men", "product_type": "Fashion", "image_url": "u"},
        ]
        assert [i["article_id"] for i in pp.select_results(pool, 5)[0]] == ["a"]


class TestTags:
    def test_tags_place_a_row_the_type_and_title_cannot(self) -> None:
        v = classify_fashion("zzz", "Aristocrat Adorn", "Jewellery, Women")
        assert v.eligible and v.source == "tags" and v.fashion_class == "jewellery"

    def test_excluded_tag_wins_over_a_fashion_tag_and_the_title_noun(self) -> None:
        assert is_fashion_item("zzz", "Pretty Kurta Set", ["kurta"])
        assert not is_fashion_item("zzz", "Pretty Kurta Set", ["kurta", "gift hamper"])

    def test_a_fashion_tag_cannot_rescue_a_box_title(self) -> None:
        # also pinned at the veto level: the tag step runs first and would admit the row
        assert not is_fashion_item("zzz", "Lehenga Box Velvet Maroon", "lehenga")
        assert fa._title_veto("zzz", "Lehenga Box Velvet Maroon", "lehenga box velvet maroon")

    def test_tags_do_not_rescue_an_excluded_product_type(self) -> None:
        assert not is_fashion_item("hampers", "Bridal Hamper", "jewellery")

    def test_null_and_garbage_tags_are_ignored(self) -> None:
        assert not is_fashion_item("zzz", "Aristocrat Adorn", float("nan"))
        assert not is_fashion_item("zzz", "Aristocrat Adorn", 42)


class TestAllowlistData:
    def test_loads_and_is_versioned(self) -> None:
        al = load_allowlist()
        assert al.version == 1
        assert len(al.type_class) > 250
        assert set(al.type_class.values()) == set(fa.FASHION_CLASSES)

    def test_hampers_are_excluded_types_and_not_fashion_types(self) -> None:
        al = load_allowlist()
        for t in ("gift hamper", "hampers", "rakhi hamper", "giftables"):
            assert t in al.excluded and t not in al.type_class
        assert "hamper" in al.title_excluded_groups

    def test_a_type_listed_twice_is_rejected(self) -> None:
        raw = {
            "version": 1,
            "fashion_types": {"garment": ["kurta"], "footwear": ["kurta"]},
            "generic_types": [],
            "excluded_types": {},
            "title_fallback": {"fashion_categories": [], "excluded_groups": []},
            "tag_rules": {},
        }
        with pytest.raises(ValueError, match="kurta"):
            fa._build(raw)

    def test_unknown_class_is_rejected(self) -> None:
        raw = {
            "version": 1,
            "fashion_types": {"furniture": ["sofa"]},
            "generic_types": [],
            "excluded_types": {},
            "title_fallback": {"fashion_categories": [], "excluded_groups": []},
            "tag_rules": {},
        }
        with pytest.raises(ValueError, match="furniture"):
            fa._build(raw)


class TestMaskAndKillSwitch:
    def _df(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "prod_name": [
                    "Brocade Lehenga Box",
                    "Red Bridal Lehenga Choli",
                    "Gold Flower Beaded Phone Case",
                    "Aristocrat Adorn",
                ],
                "product_type_name": ["lehenga", "lehenga", "Fashion", "zzz"],
            }
        )

    def test_mask_is_true_for_eligible_rows_only(self) -> None:
        assert fashion_mask(self._df()).tolist() == [False, True, False, False]

    def test_category_column_is_ignored_the_allowlist_decides(self) -> None:
        df = self._df()
        df["category"] = "garment"  # a stale build-time column must not admit a box
        assert fashion_mask(df).tolist() == [False, True, False, False]

    def test_tags_column_is_used_when_present(self) -> None:
        df = self._df()
        df["tags"] = [None, None, None, "jewellery"]
        assert fashion_mask(df).tolist() == [False, True, False, True]

    def test_missing_columns_fail_closed(self) -> None:
        assert fashion_mask(pd.DataFrame({"x": [1, 2]})).tolist() == [False, False]

    def test_select_results_drops_unknown_and_reports_the_stores(self) -> None:
        def it(aid: str, store: str, title: str, ptype: str) -> dict:
            return {
                "article_id": aid, "store": store, "prod_name": title, "price_inr": 900.0,
                "gender": "women", "product_type": ptype, "image_url": f"u/{aid}",
            }

        pool = [
            it("a", "ishhaara", "Gold Flower Beaded Phone Case", "Fashion"),
            it("b", "voylla", "Bloom & Glow Gift Hamper", "gift hamper"),
            it("c", "tjori", "Pink Mirror Work Lehenga", "lehenga"),
            it("d", "kisah", "Aristocrat Adorn", "zzz"),
            it("e", "libas", "Teal Kurta Set", "kurta"),
        ]
        out, rep = pp.select_results(pool, 5)
        assert [i["article_id"] for i in out] == ["c", "e"]
        assert rep["removed"]["non_fashion"] == 3
        assert rep["non_fashion_stores"] == {"ishhaara": 1, "voylla": 1, "kisah": 1}

    def test_kill_switch_zero_disables_the_allowlist_entirely(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pool = [
            {"article_id": "a", "store": "ishhaara", "prod_name": "Gold Phone Case",
             "price_inr": 900.0, "gender": "women", "product_type": "Fashion", "image_url": "u"},
            {"article_id": "b", "store": "ishhaara", "prod_name": "Brocade Lehenga Box",
             "price_inr": 900.0, "gender": "women", "product_type": "lehenga", "image_url": "v"},
        ]
        assert pp.select_results(pool, 5)[0] == []
        monkeypatch.setenv(NON_FASHION_FILTER_ENV, "0")
        out, rep = pp.select_results(pool, 5)
        assert {i["article_id"] for i in out} == {"a", "b"}
        assert "non_fashion" not in rep["removed"]


class TestColdStart:
    def test_mask_over_a_large_frame_is_fast_and_retains_nothing(self) -> None:
        titles = [f"Style {i} Embroidered Kurta Set" for i in range(20000)]
        df = pd.DataFrame({"prod_name": titles, "product_type_name": ["kurta"] * len(titles)})
        before = fa._classify_cached.cache_info().currsize
        t0 = time.perf_counter()
        mask = fashion_mask(df)
        elapsed = time.perf_counter() - t0
        assert mask.all()
        assert elapsed < 5.0  # ~0.3 s measured; the bound only catches an accidental O(n^2)
        assert fa._classify_cached.cache_info().currsize == before  # the scan bypasses the cache
