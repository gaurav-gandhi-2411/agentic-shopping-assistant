"""Phase B Part 1 — single-look gender consistency + slot quality.

Covers the real-world bug: a saved women's look contained a women's rust dress
+ MEN'S cardigan + MEN'S formal shoes + a novelty "Luxury Piano Shape Handbag".

Sections:
  1. slots.classify_item / SLOT_ALLOWED_CLASSES / is_slot_type_allowed — the
     hard slot-type gate, incl. the live-proven "paperbag pants badged
     Accessory" bug and the more general co-ord-set name-vs-product_type bug.
  2. slots.accessory_query_matches — accessory family gating.
  3. slots.is_novelty_item — the literal "Luxury Piano Shape Handbag" test.
  4. slots.is_gender_neutral_accessory / is_western_marker_item.
  5. slots.resolve_look_gender — gender resolution precedence, incl. the
     image-upload owned-anchor "no gender in text" scenario.
  6. coherence.colour_score — rust + navy/cream harmony (muted-coordinating tier).
  7. composer._find_best_candidate — retrieval-time gender hard filter, the
     two-bottom-slots regression, gender-neutral-accessory fallback, honest
     suppression.
  8. composer.compose_outfit_variants — guaranteed-distinct variants.
  9. Offline real-index composition checks (requires_index) — printed evidence
     for an office look, a men's casual look, a sangeet look, and 3-variant
     pairwise-disjoint complements.

Uses data/processed/unified for the requires_index checks (per project
convention — see tests/test_occasion_outfit_and_refinement.py).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.agents.outfit.coherence import (
    colour_score,
    is_coherent_candidate,
    is_western_register_occasion,
)
from src.agents.outfit.composer import (
    _find_best_candidate,
    bridal_jewellery_family,
    compose_outfit,
    compose_outfit_variants,
)
from src.agents.outfit.slots import (
    SLOT_ALLOWED_CLASSES,
    accessory_query_matches,
    classify_item,
    is_casual_marker_item,
    is_gender_neutral_accessory,
    is_multi_piece_set,
    is_novelty_item,
    is_slot_type_allowed,
    is_western_marker_item,
    resolve_look_gender,
    split_accessory_query_by_family,
)
from src.catalogue.cleaning import is_kids_item

UNIFIED_DIR = Path("data/processed/unified")


# ---------------------------------------------------------------------------
# 1. classify_item / SLOT_ALLOWED_CLASSES / is_slot_type_allowed
# ---------------------------------------------------------------------------


class TestSlotAllowedClassesDisjoint:
    """Each slot's allowed classify_item() classes must be pairwise disjoint —
    this is what makes it structurally impossible for a bottom-classified item
    to also be a valid "accessory" candidate (the live-proven bug: pants badged
    "Accessory")."""

    def test_all_slot_classes_pairwise_disjoint(self) -> None:
        names = list(SLOT_ALLOWED_CLASSES.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = SLOT_ALLOWED_CLASSES[names[i]], SLOT_ALLOWED_CLASSES[names[j]]
                assert not (a & b), f"{names[i]} and {names[j]} share classes: {a & b}"

    def test_five_known_slots_present(self) -> None:
        assert set(SLOT_ALLOWED_CLASSES.keys()) == {
            "top", "bottom", "footwear", "outerwear", "accessory",
        }


class TestClassifyItemAccessoryWordBoundary:
    """Live-proven bug: "Stevie|100% Cotton Regular Paperbag Waist Pants"
    (product_type="trousers") must NEVER classify as "accessory" just because
    the freeform name contains the substring "bag" (inside "Paperbag")."""

    def test_paperbag_pants_classified_as_bottom_not_accessory(self) -> None:
        result = classify_item("trousers", "Stevie|100% Cotton Regular Paperbag Waist Pants")
        assert result == "western_bottom"

    def test_capri_not_misclassified_as_accessory_via_cap_substring(self) -> None:
        result = classify_item("shorts", "Women Capri Pants")
        assert result != "accessory"

    def test_real_bag_product_type_is_accessory(self) -> None:
        assert classify_item("bag", "Designer Sling Bag") == "accessory"

    def test_dupatta_is_accessory(self) -> None:
        assert classify_item("dupatta", "Silk Dupatta") == "accessory"

    def test_belt_watch_cap_are_accessory(self) -> None:
        assert classify_item("Belts", "Vegan Reversible Formal Belt") == "accessory"
        assert classify_item("Clothing Accessories", "Baseball Cap") == "accessory"


class TestClassifyItemTrustsProductTypeOverCoordSetName:
    """Real catalogue rows are often co-ord/bundle listings whose freeform NAME
    mentions OTHER garment parts too (e.g. a top sold as "Crop Top WITH
    PALAZZO"). classify_item must trust the authoritative product_type facet
    over incidental name-text keyword collisions — this generalises the
    "paperbag" bug beyond substring collisions to whole-word ones.
    """

    def test_top_product_type_stays_top_despite_palazzo_in_name(self) -> None:
        result = classify_item(
            "top", "Ethnic Floral Printed & Embroidered Crop Top with Palazzo - Green"
        )
        assert result == "western_top"

    def test_kurta_product_type_stays_ethnic_top_despite_trousers_in_name(self) -> None:
        result = classify_item(
            "kurta", "Khushal K Women Black Ethnic Motifs Printed Kurta with Palazzos & With Dupatta"
        )
        assert result == "ethnic_top"

    def test_generic_product_type_falls_back_to_name_scan(self) -> None:
        """When product_type itself is an uninformative catch-all ("Fashion"),
        classification still falls back to scanning the name text (unchanged
        legacy behaviour) — this is NOT a regression, just a lower-priority path."""
        assert classify_item("Fashion", "Cotton Kurta") == "ethnic_top"


class TestIsSlotTypeAllowed:
    """The hard slot-type gate: a candidate whose class isn't in the slot's
    allowed set is rejected before it can ever be scored."""

    def test_paperbag_pants_rejected_from_accessory_slot(self) -> None:
        assert is_slot_type_allowed(
            "accessory", "trousers", "Stevie|100% Cotton Regular Paperbag Waist Pants"
        ) is False

    def test_paperbag_pants_allowed_in_bottom_slot(self) -> None:
        assert is_slot_type_allowed(
            "bottom", "trousers", "Stevie|100% Cotton Regular Paperbag Waist Pants"
        ) is True

    def test_top_classified_coord_item_rejected_from_bottom_slot(self) -> None:
        """The two-bottom-slots regression: a top-typed co-ord listing whose
        name mentions "palazzo" must never fill the "bottom" slot alongside a
        real bottom."""
        assert is_slot_type_allowed(
            "bottom", "top", "Ethnic Floral Printed & Embroidered Crop Top with Palazzo - Green"
        ) is False

    def test_footwear_rejected_outside_footwear_slot(self) -> None:
        assert is_slot_type_allowed("accessory", "footwear", "White Sneakers") is False
        assert is_slot_type_allowed("footwear", "footwear", "White Sneakers") is True

    def test_unknown_slot_name_is_permissive(self) -> None:
        assert is_slot_type_allowed("not_a_real_slot", "trousers", "Jeans") is True


# ---------------------------------------------------------------------------
# 2. accessory_query_matches
# ---------------------------------------------------------------------------


class TestAccessoryQueryMatches:
    def test_dupatta_query_rejects_handbag(self) -> None:
        assert accessory_query_matches("dupatta ethnic dupatta", "bag", "Sling Bag") is False

    def test_dupatta_query_accepts_dupatta(self) -> None:
        assert accessory_query_matches("dupatta ethnic dupatta", "dupatta", "Silk Dupatta") is True

    def test_bag_query_rejects_dupatta(self) -> None:
        assert accessory_query_matches(
            "handbag sling bag earrings women accessory", "dupatta", "Silk Dupatta"
        ) is False

    def test_belt_watch_cap_query_rejects_dupatta(self) -> None:
        assert accessory_query_matches(
            "belt watch cap men accessory", "dupatta", "Silk Dupatta"
        ) is False

    def test_unrecognised_query_is_permissive(self) -> None:
        assert accessory_query_matches("some unrelated query text", "bag", "Sling Bag") is True


# ---------------------------------------------------------------------------
# 2b. split_accessory_query_by_family — bridal jewellery retrieval-pool fix
# ---------------------------------------------------------------------------


class TestSplitAccessoryQueryByFamily:
    """2026-07-19 bridal jewellery gap fix: a combined multi-family accessory
    query (e.g. the bridal ethnic_one_piece slot's own "dupatta jewellery
    clutch ethnic accessory") never surfaced a single jewellery candidate in
    retrieval, even at a top-500 window, because dupatta/clutch listings'
    own catalogue text so heavily overlaps the shared query terms
    ("ethnic"/"embroidered"/"accessory") that they crowd out every other
    family. See the function's docstring for the live-index evidence.
    """

    def test_bridal_query_splits_into_three_family_queries(self) -> None:
        sub_queries = split_accessory_query_by_family(
            "dupatta jewellery clutch ethnic accessory festive embroidered"
        )
        assert len(sub_queries) == 3
        # Each sub-query keeps ONLY its own family's word(s) plus every
        # non-family (register/occasion) word — never another family's word.
        joined = " ".join(sub_queries)
        dupatta_query = next(q for q in sub_queries if "dupatta" in q)
        jewellery_query = next(q for q in sub_queries if "jewellery" in q)
        clutch_query = next(q for q in sub_queries if "clutch" in q)
        assert "jewellery" not in dupatta_query and "clutch" not in dupatta_query
        assert "dupatta" not in jewellery_query and "clutch" not in jewellery_query
        assert "dupatta" not in clutch_query and "jewellery" not in clutch_query
        # Register/occasion tokens are preserved in every split sub-query.
        for q in sub_queries:
            assert "ethnic" in q and "accessory" in q
            assert "festive" in q and "embroidered" in q
        assert joined  # sanity: non-empty

    def test_single_family_query_is_not_split(self) -> None:
        # "dupatta ethnic dupatta" only ever matches the DUPATTA family —
        # every single-family accessory SlotSpec must be a full no-op here.
        assert split_accessory_query_by_family("dupatta ethnic dupatta") == []
        assert split_accessory_query_by_family(
            "pocket square safa ethnic accessory"
        ) == []

    def test_unrecognised_query_is_not_split(self) -> None:
        assert split_accessory_query_by_family("some unrelated query text") == []

    def test_two_family_menswear_default_query_splits(self) -> None:
        # The default men's accessory query spans BELT_WATCH + EYEWEAR_CAP.
        sub_queries = split_accessory_query_by_family("belt watch cap men accessory")
        assert len(sub_queries) == 2


# ---------------------------------------------------------------------------
# 3. is_novelty_item — literal piano-handbag rejection
# ---------------------------------------------------------------------------


class TestIsNoveltyItem:
    def test_luxury_piano_shape_handbag_is_rejected(self) -> None:
        assert is_novelty_item("Luxury Piano Shape Handbag") is True

    def test_dachshund_crossbody_bag_without_literal_shape_word_is_rejected(self) -> None:
        assert is_novelty_item("Designer Dachshund Crossbody Bag") is True

    def test_costume_and_cosplay_rejected(self) -> None:
        assert is_novelty_item("Halloween Costume Dress") is True
        assert is_novelty_item("Anime Cosplay Outfit") is True

    def test_v_shape_waist_jegging_not_rejected(self) -> None:
        """No object/instrument word present — must NOT false-positive."""
        assert is_novelty_item("Black V-shape Waist Cotton Blend Bootcut Jegging") is False

    def test_novelty_town_brand_name_not_rejected(self) -> None:
        """"novelty" is not itself a denylist word — the real brand "Novelty
        Town" (an oversized-tee brand) must not be caught."""
        assert is_novelty_item("Novelty Town Lavender Oversized T-Shirt") is False

    def test_football_shoes_not_rejected(self) -> None:
        """"football" alone (no bag-family word) must not reject legitimate
        football shoes/shorts."""
        assert is_novelty_item("Football Shoes For Men (Green, Blue)") is False

    def test_football_shaped_handbag_is_rejected(self) -> None:
        assert is_novelty_item("Football Shaped Handbag With Zip & Handle") is True

    def test_flamingo_pink_shirt_not_rejected(self) -> None:
        """"flamingo" as a colour name ("Flamingo Pink") must not be caught."""
        assert is_novelty_item("Lavish Flamingo Pink 100% Linen Shirt") is False

    def test_plain_garment_not_rejected(self) -> None:
        assert is_novelty_item("Black Cotton Trousers") is False


class TestIsKidsItem:
    """S5 fix: juniors/girls/boys/kids garments mislabeled as adult inventory
    (catalogue gender column derives from index_group_name, which buckets
    juniors/kids SKUs under "Ladieswear"/"Menswear" alongside real adult
    items) — live-proven bug: a "M&H Juniors Girls Blue Straight Knee Length
    Denim Skirts" item (gender="women") filled an office look's bottom slot.
    """

    def test_juniors_girls_denim_skirt_rejected(self) -> None:
        assert is_kids_item("M&H Juniors Girls Blue Straight Knee Length Denim Skirts") is True

    def test_juniors_kids_top_rejected(self) -> None:
        assert is_kids_item("Juniors by Lifestyle Kids-Girls White Pure Cotton Print Top") is True

    def test_boys_item_rejected(self) -> None:
        assert is_kids_item("Boys Blue Cotton Shirt") is True

    def test_kids_item_rejected(self) -> None:
        assert is_kids_item("Kids Party Wear Dress") is True

    def test_plain_adult_garment_not_rejected(self) -> None:
        assert is_kids_item("Women Black Solid A-Line Dress") is False

    def test_empty_name_not_rejected(self) -> None:
        assert is_kids_item("") is False
        assert is_kids_item(None) is False


class TestIsCasualMarkerItem:
    """Phase B task 2: an adult, correctly-gendered item can still be casual-
    register and leak into a formal look — live-proven bug: "black top for
    office for women" -> Style this -> bottom slot filled with "ONLY Women
    Blue Solid Denim Mini Skirts" (adult item, NOT caught by is_kids_item)."""

    def test_denim_mini_skirt_rejected(self) -> None:
        assert is_casual_marker_item("ONLY Women Blue Solid Denim Mini Skirts") is True

    def test_denim_alone_rejected_regardless_of_intervening_words(self) -> None:
        """Conservative-by-design: "denim" is rejected standalone, not just as
        part of "denim skirt"/"denim jeans" — a hypothetical "denim-look
        tailored trouser" is still rejected rather than carving out a
        fabric-look exception."""
        assert is_casual_marker_item("Denim-look Tailored Trouser") is True

    def test_jeans_rejected(self) -> None:
        assert is_casual_marker_item("Slim Fit Blue Jeans") is True

    def test_shorts_rejected(self) -> None:
        assert is_casual_marker_item("Cotton Chino Shorts") is True

    def test_joggers_rejected(self) -> None:
        assert is_casual_marker_item("Grey Jersey Joggers") is True

    def test_cargo_rejected(self) -> None:
        assert is_casual_marker_item("Khaki Cargo Trousers") is True

    def test_distressed_rejected(self) -> None:
        assert is_casual_marker_item("Distressed Denim Jacket") is True

    def test_ripped_rejected(self) -> None:
        assert is_casual_marker_item("Ripped Skinny Jeans") is True

    def test_leisure_set_rejected(self) -> None:
        """2026-08-10 extension: real miss -- "Roadster Women Elegant Mauve
        Solid Leisure Set Co-Ords" surfaced for "office wear for women" after
        the shrug-classification fix vacated its rank. All 5 catalogue-wide
        "leisure" hits audited: 2 already caught by the "tees?" marker
        (Late Checkout Leisure Club oversized tees), the other 3 (this one's
        family) all carry an identical desc naming it loungewear."""
        assert is_casual_marker_item("Roadster Women Elegant Mauve Solid Leisure Set Co-Ords") is True

    def test_bare_casual_rejected(self) -> None:
        """2026-07-30 extension: the bare word "casual" is now itself a
        casual-register marker — catalogue-audited root cause of the reception/
        wedding_guest western-formal-capable-type false positive (a "Casual
        Trouser" was previously accepted purely because its product_type
        facet equalled the old allow-list keyword "trousers")."""
        assert is_casual_marker_item("Grey Solid Uno Fit Casual Trouser") is True

    def test_semi_casual_not_rejected(self) -> None:
        """"semi casual" is a real, distinct business-casual register in this
        catalogue (467 rows) — must stay admissible for formal-register
        looks, not caught by the new bare-"casual" pattern."""
        assert is_casual_marker_item("Black Solid Smart Fit Semi Casual Shirt") is False

    def test_smart_casual_not_rejected(self) -> None:
        """"smart casual" (6 rows) is likewise business-casual, not fully
        casual."""
        assert is_casual_marker_item("Blue Checked Smart Casual Blazer") is False

    def test_plain_tailored_trouser_not_rejected(self) -> None:
        assert is_casual_marker_item("Black Formal Tailored Trousers") is False

    def test_plain_skirt_not_rejected(self) -> None:
        """A non-denim, non-mini skirt (e.g. a tailored pencil skirt) is not
        a casual marker on its own."""
        assert is_casual_marker_item("Black Formal Pencil Skirt") is False

    def test_empty_name_not_rejected(self) -> None:
        assert is_casual_marker_item("") is False
        assert is_casual_marker_item(None) is False


class TestFindBestCandidateFormalityGateRejectsCasualBottom:
    """Phase B task 2: the hard formality gate in _find_best_candidate, wired
    at the same choke point as is_kids_item — must reject a casual-marker
    candidate for a formality>=3 occasion (office) even though it is an adult,
    correctly-gendered item that would otherwise win the slot on score alone.
    """

    def test_denim_mini_skirt_rejected_for_office(self) -> None:
        denim_mini_skirt = {
            "article_id": "ONLY1",
            "prod_name": "ONLY Women Blue Solid Denim Mini Skirts",
            "display_name": "ONLY Women Blue Solid Denim Mini Skirts",
            "product_type": "skirt",
            "colour": "blue",
            "gender": "women",
            "score": 0.99,
            "price_inr": 799.0,
            "store": "myntra",
            "detail_desc": "",
        }
        retriever = _FilterRecordingRetriever([denim_mini_skirt])
        winner = _find_best_candidate(
            query="trousers formal tailored",
            slot_name="bottom",
            occasion_slug="office",
            gender="women",
            anchor_colour="black",
            seen_ids=set(),
            seen_prod_colour=set(),
            retriever=retriever,
            budget_remaining=None,
            pairing_stats=None,
            anchor_class="western_top",
        )
        assert winner is None

    def test_same_item_still_rejected_for_casual_occasion_on_its_own_merit(self) -> None:
        """Sanity check that the formality gate is occasion-conditional: for a
        casual occasion (formality=1), the denim mini skirt is NOT rejected by
        the formality gate (though it may still be rejected/accepted by other
        gates on its own facets — this test only isolates the new gate)."""
        denim_mini_skirt = {
            "article_id": "ONLY2",
            "prod_name": "ONLY Women Blue Solid Denim Mini Skirts",
            "display_name": "ONLY Women Blue Solid Denim Mini Skirts",
            "product_type": "skirt",
            "colour": "blue",
            "gender": "women",
            "score": 0.99,
            "price_inr": 799.0,
            "store": "myntra",
            "detail_desc": "",
        }
        retriever = _FilterRecordingRetriever([denim_mini_skirt])
        winner = _find_best_candidate(
            query="trousers jeans skirt casual",
            slot_name="bottom",
            occasion_slug="casual",
            gender="women",
            anchor_colour="black",
            seen_ids=set(),
            seen_prod_colour=set(),
            retriever=retriever,
            budget_remaining=None,
            pairing_stats=None,
            anchor_class="western_top",
        )
        assert winner is not None
        assert winner["article_id"] == "ONLY2"


class TestIsMultiPieceSet:
    """Phase B product gap 2: a multi-piece SET listing ("Anarkali Sharara
    Set", "Kurta Set with Dupatta", a "Co-Ord Set") is a WHOLE OUTFIT, not a
    single garment, and must never fill a single complement slot. Live-proven:
    product_type_name="sharara" alone classifies as "ethnic_bottom" (a plain
    single garment), never inspecting the freeform name for the "Set" signal.
    """

    def test_anarkali_sharara_set_detected_via_name_signal(self) -> None:
        """The exact live-proven item: product_type="sharara" alone gives no
        set signal — the freeform name's 2 distinct garment nouns (anarkali +
        sharara) plus "Set" is what catches it."""
        assert is_multi_piece_set(
            "sharara", "Quirky Floral Printed Cotton Anarkali Sharara Set - Off White"
        ) is True

    def test_top_and_trousers_set_detected_via_name_signal(self) -> None:
        assert is_multi_piece_set(
            "trousers", "Sangria Women Green Cotton Linen Solid Top & Cropped Trousers Set"
        ) is True

    def test_coord_product_type_detected_via_product_type_signal(self) -> None:
        """product_type="coord" alone is a dedicated set-type value — no
        second garment noun needed in the name."""
        assert is_multi_piece_set("coord", "Brown Abstract Printed Cotton Blend Co-Ord Set") is True

    def test_suit_sets_product_type_detected_via_product_type_signal(self) -> None:
        assert is_multi_piece_set("Suit Sets", "Monochrome Ethnic Suit Set") is True

    def test_plain_palazzo_not_a_set(self) -> None:
        """A single palazzo bottom is not a set — no "set" word in the name."""
        assert is_multi_piece_set("palazzo", "Saadgi Women Red Ethnic Motifs Embroidered Palazzos") is False

    def test_set_of_2_same_garment_pack_not_a_multi_piece_set(self) -> None:
        """A "Set of 2" pack of the SAME garment (e.g. 2 pairs of palazzos)
        is not a multi-piece OUTFIT set — only 1 distinct garment noun."""
        assert is_multi_piece_set(
            "palazzo", "TAG 7 Women Set of 2 White & Red Solid Flared Palazzos"
        ) is False

    def test_plain_trousers_not_a_set(self) -> None:
        assert is_multi_piece_set("trousers", "RAREISM Women Pink Tailored High-Rise Trousers") is False

    def test_empty_name_not_a_set(self) -> None:
        assert is_multi_piece_set("trousers", "") is False
        assert is_multi_piece_set("trousers", None) is False


class TestFindBestCandidateMultiPieceSetRejected:
    """Live-proven bug: "office look for women" board's bottom slot filled
    with "Quirky Floral Printed Cotton Anarkali Sharara Set" — a whole
    2-piece outfit, not a single bottom. Must never win a complement slot,
    regardless of occasion (a set is never a single garment, ethnic occasions
    included — see the sangeet regression test)."""

    def _sharara_set(self, article_id: str = "SET1") -> dict:
        return {
            "article_id": article_id,
            "prod_name": "Quirky Floral Printed Cotton Anarkali Sharara Set - Off White",
            "display_name": "Quirky Floral Printed Cotton Anarkali Sharara Set - Off White",
            "product_type": "sharara",
            "colour": "off white",
            "gender": "women",
            "score": 0.99,
            "price_inr": 1999.0,
            "store": "myntra",
            "detail_desc": "",
        }

    def test_sharara_set_never_fills_office_bottom_slot(self) -> None:
        retriever = _FilterRecordingRetriever([self._sharara_set()])
        winner = _find_best_candidate(
            query="trousers formal tailored",
            slot_name="bottom",
            occasion_slug="office",
            gender="women",
            anchor_colour="black",
            seen_ids=set(),
            seen_prod_colour=set(),
            retriever=retriever,
            budget_remaining=None,
            pairing_stats=None,
            anchor_class="western_top",
        )
        assert winner is None

    def test_sharara_set_never_fills_sangeet_bottom_slot_either(self) -> None:
        """A multi-piece set is rejected regardless of occasion — this gate
        is NOT occasion-conditional, unlike the formality/western-register
        gates (a set is never appropriate for a single slot, even ethnic)."""
        retriever = _FilterRecordingRetriever([self._sharara_set(article_id="SET2")])
        winner = _find_best_candidate(
            query="sharara lehenga festive embellished",
            slot_name="bottom",
            occasion_slug="sangeet",
            gender="women",
            anchor_colour="red",
            seen_ids=set(),
            seen_prod_colour=set(),
            retriever=retriever,
            budget_remaining=None,
            pairing_stats=None,
            anchor_class="ethnic_top",
        )
        assert winner is None


class TestWesternRegisterGateOffice:
    """Phase B product gap 1: symmetric to the ETHNIC_ONLY gate — a
    WESTERN_REGISTER occasion (office) must reject ethnic-classified
    complements and explicit festive/quirky markers. Must NOT gate
    wedding_guest or other ethnic-heavy/only occasions (those already have
    their own, opposite-direction gates)."""

    def test_ethnic_kurta_rejected_for_office_bottom_via_coherence_gate(self) -> None:
        item = {
            "product_type": "sharara",
            "prod_name": "Quirky Floral Printed Cotton Anarkali Sharara Set - Off White",
            "gender": "women",
        }
        assert is_coherent_candidate(item, "office", "women", "bottom") is False

    def test_plain_ethnic_palazzo_rejected_for_office(self) -> None:
        """Even a NON-quirky, non-set plain palazzo is rejected for office —
        the gate is class-based (is_ethnic_item), not just a marker denylist."""
        item = {"product_type": "palazzo", "prod_name": "Black Palazzo Trousers", "gender": "women"}
        assert is_coherent_candidate(item, "office", "women", "bottom") is False

    def test_festive_marker_rejected_for_office_even_if_western_classified(self) -> None:
        item = {"product_type": "top", "prod_name": "Quirky Festive Print Top", "gender": "women"}
        assert is_coherent_candidate(item, "office", "women", "top") is False

    def test_western_tailored_trouser_allowed_for_office(self) -> None:
        item = {
            "product_type": "trousers",
            "prod_name": "RAREISM Women Pink Tailored High-Rise Trousers",
            "gender": "women",
        }
        assert is_coherent_candidate(item, "office", "women", "bottom") is True

    def test_ethnic_item_not_gated_for_wedding_guest(self) -> None:
        """The gate must be scoped to "office" only — an ethnic kurta/lehenga
        item must still be ALLOWED for wedding_guest (an ethnic_heavy
        occasion), never rejected by the new western-register gate."""
        item = {"product_type": "lehenga", "prod_name": "Red Embroidered Lehenga", "gender": "women"}
        assert is_coherent_candidate(item, "wedding_guest", "women", "one_piece") is True

    def test_ethnic_item_not_gated_for_casual(self) -> None:
        """casual is EITHER-lean but NOT in _WESTERN_REGISTER_OCCASIONS —
        an ethnic kurta must still be allowed for a casual look."""
        item = {"product_type": "kurta", "prod_name": "Cotton Printed Kurta", "gender": "women"}
        assert is_coherent_candidate(item, "casual", "women", "top") is True

    def test_is_western_register_occasion_helper(self) -> None:
        assert is_western_register_occasion("office") is True
        assert is_western_register_occasion("wedding_guest") is False
        assert is_western_register_occasion("casual") is False

    def test_jodhpuri_blazer_rejected_for_office(self) -> None:
        # 2026-07-25 fix: "Jodhpuri" names a structured Indian formal jacket
        # style, not Western business tailoring — real strict-eval miss.
        item = {
            "product_type": "blazer",
            "prod_name": "Men's Navy Blue Sequin Geometric Jodhpuri Blazer with Satin Lining",
            "gender": "men",
        }
        assert is_coherent_candidate(item, "office", "men", "outerwear") is False

    def test_plain_jodhpuri_mention_outside_outerwear_not_rejected(self) -> None:
        # _JODHPURI_OUTERWEAR_RE requires an outerwear garment word alongside
        # "jodhpuri" in the same name — a bare "Jodhpuri Mojaris" FOOTWEAR
        # item (not a blazer/jacket) must not be caught by this gate.
        item = {
            "product_type": "footwear",
            "prod_name": "Tan Leather Men's Classic Jodhpuri Mojaris",
            "gender": "men",
        }
        assert is_coherent_candidate(item, "office", "men", "footwear") is True

    def test_ethnic_footwear_pairing_desc_rejected_for_office_blazer(self) -> None:
        # 2026-07-25 fix: this catalogue's dominant ethnic-crossover-blazer
        # marketing template recommends styling WITH ethnic footwear even
        # when the item's own name has no festive/quirky word.
        item = {
            "product_type": "blazer",
            "prod_name": "Men's Navy Blue Zig Zag Glitter Silk Blend Blazer",
            "gender": "men",
            "detail_desc": (
                "Get a perfect ethnic look with this jacket by VASTRAMAY for any "
                "traditional occasion. Style it with a kurta and mojris for a "
                "complete look."
            ),
        }
        assert is_coherent_candidate(item, "office", "men", "outerwear") is False

    def test_ethnic_footwear_pairing_desc_ignored_outside_outerwear(self) -> None:
        # Same marker words appear catalogue-wide on unrelated product types
        # (footwear listings ARE juttis, kurtas mention them as a styling
        # accessory) — must never fire outside the outerwear product types.
        item = {
            "product_type": "footwear",
            "prod_name": "Women's Jutti",
            "gender": "women",
            "detail_desc": "Handcrafted leather jutti, pairs well with a kurta.",
        }
        assert is_coherent_candidate(item, "office", "women", "footwear") is True
        assert is_western_register_occasion("party_evening") is False

    def test_indowestern_rejected_for_office(self) -> None:
        # 2026-07-25 out-of-sample validation finding: "Beige Jacquard Indo
        # Western for Men" (product_type_name="indowestern", 586 catalogue
        # rows) surfaced for "office outfit for men". 2026-08-05: now caught
        # by is_ethnic_item itself (classify_anchor's own first-class
        # indowestern short-circuit — see slots.py), no longer a gate-4
        # special case.
        item = {
            "product_type": "indowestern",
            "prod_name": "Beige Jacquard Indo Western for Men",
            "gender": "men",
        }
        assert is_coherent_candidate(item, "office", "men", "outerwear") is False

    def test_indowestern_name_substring_in_other_types_not_rejected(self) -> None:
        # Deliberately checked against the exact product_type facet value,
        # not a name substring -- "indo-western"/"indowestern" also appears
        # inside trousers/sherwani/kurta/NIGHTWEAR rows' free-text names,
        # where a substring match would wrongly reclassify unrelated items.
        item = {
            "product_type": "nightwear",
            "prod_name": "Indo-Western Style Comfort Nightwear",
            "gender": "men",
        }
        assert is_coherent_candidate(item, "office", "men", "top") is True


def _loungewear_candidate(
    article_id: str, prod_name: str, product_type: str = "nightwear", gender: str = "men"
) -> dict:
    return {
        "article_id": article_id,
        "prod_name": prod_name,
        "display_name": prod_name,
        "product_type": product_type,
        "colour": "black",
        "gender": gender,
        "score": 0.9,
        "price_inr": 999.0,
        "store": "myntra",
        "detail_desc": "",
    }


class TestFindBestCandidateFormalEthnicLoungewearGate:
    """_score_candidates' loungewear hard gate (2026-07-31, "baraat outfit
    for men" fix): formal_ethnic occasions must reject loungewear/nightwear
    candidates outright.

    Catalogue audit (data/processed/unified/catalogue.parquet): of the 273
    catalogue-wide rows is_loungewear_text flags, 5 are NEITHER a
    composer.is_multi_piece_set listing NOR classified "unknown" by
    classify_item — i.e. they would otherwise slip straight past
    is_coherent_candidate's ethnic/western register gates into a real slot.
    Verified (each test below re-confirms with is_loungewear_text stubbed
    out) that these specific two survive EVERY pre-existing gate on their
    own and are rejected ONLY by this new one — is_coherent_candidate's
    gates 2/3 only ever reject WESTERN-classified items (is_western_item),
    so an item classify_item resolves to "outerwear" (outside is_western_
    item's western_top/bottom/one_piece set) or "ethnic_top"/"ethnic_bottom"
    is never touched by them, regardless of occasion:
      - "Shacket-Style Winter Night Suit" (product_type_name="Nightwear")
        resolves "outerwear" via slots.OUTERWEAR_KEYWORDS' "shacket" —
        slot-allowed for "outerwear", not caught by is_western_marker_item
        either (no denim/bomber/hoodie/sneaker/t-shirt/blazer word).
      - "Pink Cotton Printed Kaftan Nightdress" (product_type_name=
        "kaftan") resolves "ethnic_top" — slot-allowed for "top", and
        ethnic-classified items are exactly what gates 2/3 exist to ALLOW
        for ethnic occasions, not reject.
    Most "Top & Pyjama SET"-style listings (e.g. the exact live-repro item)
    are ALSO already rejected by the pre-existing is_multi_piece_set gate on
    their own, independent of this fix — see the "genuine ... not gated"
    tests below for why a bare, non-Set loungewear item is the sharper
    isolation case. Exercised via _find_best_candidate (not
    is_coherent_candidate directly) — see that function's own docstring for
    why this gate lives in composer._score_candidates instead."""

    def test_shacket_night_suit_rejected_for_wedding_guest_outerwear(self) -> None:
        # Real catalogue row, product_type_name="Nightwear" — classify_item
        # resolves "outerwear" via the "shacket" keyword, slot-allowed for
        # "outerwear", and NOT caught by is_coherent_candidate's gates 2/3
        # (those only reject WESTERN-classified items; "outerwear" isn't
        # one — see class docstring). Not a multi_piece_set listing either.
        item = _loungewear_candidate(
            "N1", "Shacket-Style Winter Night Suit", product_type="Nightwear", gender="women",
        )
        retriever = _FilterRecordingRetriever([item])
        winner = _find_best_candidate(
            query="outerwear festive embroidered",
            slot_name="outerwear",
            occasion_slug="wedding_guest",
            gender="women",
            anchor_colour="black",
            seen_ids=set(),
            seen_prod_colour=set(),
            retriever=retriever,
            budget_remaining=None,
            pairing_stats=None,
            anchor_class="ethnic_top",
        )
        assert winner is None

    def test_kaftan_nightdress_rejected_for_sangeet_top(self) -> None:
        # Real catalogue row, product_type_name="kaftan" -> classify_item
        # resolves ethnic_top, slot-allowed for "top" (the same class a
        # genuine festive kaftan-style kurti would resolve to).
        item = _loungewear_candidate(
            "N2", "Pink Cotton Printed Kaftan Nightdress",
            product_type="kaftan", gender="women",
        )
        retriever = _FilterRecordingRetriever([item])
        winner = _find_best_candidate(
            query="kaftan festive embroidered",
            slot_name="top",
            occasion_slug="sangeet",
            gender="women",
            anchor_colour="black",
            seen_ids=set(),
            seen_prod_colour=set(),
            retriever=retriever,
            budget_remaining=None,
            pairing_stats=None,
            anchor_class="ethnic_bottom",
        )
        assert winner is None

    def test_loungewear_not_gated_for_casual(self) -> None:
        """The gate is scoped to _FORMAL_ETHNIC_OCCASIONS only — a bare
        "night suit" query with no formal-occasion context is untouched,
        mirroring graph.py's _apply_loungewear_gate."""
        item = _loungewear_candidate(
            "N3", "Bewakoof Women White & Blue Printed Cotton Night Suit",
            product_type="top", gender="women",
        )
        retriever = _FilterRecordingRetriever([item])
        winner = _find_best_candidate(
            query="top casual",
            slot_name="top",
            occasion_slug="casual",
            gender="women",
            anchor_colour="black",
            seen_ids=set(),
            seen_prod_colour=set(),
            retriever=retriever,
            budget_remaining=None,
            pairing_stats=None,
            anchor_class="western_bottom",
        )
        assert winner is not None
        assert winner["article_id"] == "N3"

    def test_genuine_bare_patiala_pyjama_not_gated_for_wedding_guest(self) -> None:
        # Genuine ethnic wedding-appropriate bottomwear (a Patiala pyjama,
        # mistyped product_type_name="nightwear" by the catalogue; own
        # detail_desc markets it "Style this for wedding ceremonies or pujas
        # and festivals") must never be rejected by this gate — bare
        # "pyjama" without a night/lounge/top-combo signal is deliberately
        # NOT flagged by is_loungewear_text (see its docstring).
        item = _loungewear_candidate("N4", "Men's Black Cotton Blend Patiala Pyjama")
        retriever = _FilterRecordingRetriever([item])
        winner = _find_best_candidate(
            query="pyjama churidar festive embroidered",
            slot_name="bottom",
            occasion_slug="wedding_guest",
            gender="men",
            anchor_colour="black",
            seen_ids=set(),
            seen_prod_colour=set(),
            retriever=retriever,
            budget_remaining=None,
            pairing_stats=None,
            anchor_class="ethnic_top",
        )
        assert winner is not None
        assert winner["article_id"] == "N4"

    def test_genuine_aligarhi_pajama_not_gated_for_wedding_guest(self) -> None:
        # Real catalogue row, own detail_desc: "Elevate your ethnic style
        # with Navy Blue Solid Cotton Silk Blend Aligarhi Pajama for men.
        # Perfect for traditional days, festivals, weddings, and regular
        # wear." — genuine groom-adjacent ethnic bottomwear, mistyped
        # product_type_name="nightwear"; must never be rejected. Not a
        # multi_piece_set listing (no "Set"/"with"), so this specifically
        # isolates the new gate from that pre-existing one.
        item = _loungewear_candidate("N5", "Navy Blue Solid Cotton Silk Blend Aligarhi Pajama")
        retriever = _FilterRecordingRetriever([item])
        winner = _find_best_candidate(
            query="pyjama churidar festive embroidered",
            slot_name="bottom",
            occasion_slug="wedding_guest",
            gender="men",
            anchor_colour="black",
            seen_ids=set(),
            seen_prod_colour=set(),
            retriever=retriever,
            budget_remaining=None,
            pairing_stats=None,
            anchor_class="ethnic_top",
        )
        assert winner is not None
        assert winner["article_id"] == "N5"


# ---------------------------------------------------------------------------
# Phase B (follow-up): pool-underflow fallback — a live-reported regression
# where the WESTERN_REGISTER + multi-piece-set + casual-marker gates,
# correctly applied, over-filtered an office bottom-slot pool to EMPTY on the
# deployed index (a different/larger catalogue composition than this repo's
# offline unified index — see composer._find_best_candidate's pool-underflow
# comment for the full root-cause writeup). The fix is retrieval-side: a
# stronger western-lexical query (slots._default_bottom_query) plus a second
# retrieval pass filtered by product_type_name="trousers" (a catalogue FACET,
# immune to embedding-ranking dilution) when the first pass yields zero
# survivors.
# ---------------------------------------------------------------------------


class TestDefaultBottomQueryWesternLexicalStrength:
    def test_office_bottom_query_has_explicit_western_vocabulary(self) -> None:
        from src.agents.outfit.slots import _default_bottom_query

        query = _default_bottom_query("office").lower()
        assert "trousers" in query
        assert "pants" in query
        assert "western" in query

    def test_casual_bottom_query_unchanged(self) -> None:
        from src.agents.outfit.slots import _default_bottom_query

        assert _default_bottom_query("casual") == "trousers jeans skirt"


class _CallRecordingAdversarialRetriever:
    """Simulates a live-index pool composition where the UNFILTERED query
    surfaces only an ethnic multi-piece set (fully gated to empty), but a
    product_type_name="trousers" facet filter finds a genuine western
    trouser the first pass never ranked into its top-40 window."""

    def __init__(self, second_pass_items: list[dict] | None = None) -> None:
        self.calls: list[dict] = []
        self._second_pass_items = second_pass_items

    def search(self, query: str, top_k: int = 20, filters: dict | None = None) -> list[dict]:
        self.calls.append({"query": query, "top_k": top_k, "filters": filters})
        if filters and filters.get("product_type_name"):
            return list(self._second_pass_items or [])
        return [
            {
                "article_id": "SET1",
                "prod_name": "Quirky Floral Printed Cotton Anarkali Sharara Set - Off White",
                "display_name": "Quirky Floral Printed Cotton Anarkali Sharara Set - Off White",
                "product_type": "sharara",
                "colour": "off white",
                "gender": "women",
                "score": 0.99,
                "price_inr": 1999.0,
                "store": "myntra",
                "detail_desc": "",
            }
        ]


def _western_trouser(article_id: str = "TROUSER1") -> dict:
    return {
        "article_id": article_id,
        "prod_name": "RAREISM Women Pink Tailored High-Rise Trousers",
        "display_name": "RAREISM Women Pink Tailored High-Rise Trousers",
        "product_type": "trousers",
        "colour": "pink",
        "gender": "women",
        "score": 0.5,
        "price_inr": 1299.0,
        "store": "myntra",
        "detail_desc": "",
    }


class TestPoolUnderflowFallback:
    def test_second_pass_fires_when_first_pass_fully_gated(self) -> None:
        retriever = _CallRecordingAdversarialRetriever(second_pass_items=[_western_trouser()])
        winner = _find_best_candidate(
            query="trousers pants tailored western formal office wear",
            slot_name="bottom",
            occasion_slug="office",
            gender="women",
            anchor_colour="black",
            seen_ids=set(),
            seen_prod_colour=set(),
            retriever=retriever,
            budget_remaining=None,
            pairing_stats=None,
            anchor_class="western_top",
        )
        assert winner is not None
        assert winner["article_id"] == "TROUSER1"
        # Exactly 2 calls: first pass (gender only), second pass (gender + product_type_name).
        assert len(retriever.calls) == 2
        assert retriever.calls[1]["filters"] == {"gender": "women", "product_type_name": "trousers"}

    def test_still_suppressed_when_second_pass_also_empty(self) -> None:
        """Honest suppression is the last resort — if even the narrowed
        product_type_name retry finds nothing, the slot stays empty rather
        than forcing a fill."""
        retriever = _CallRecordingAdversarialRetriever(second_pass_items=[])
        winner = _find_best_candidate(
            query="trousers pants tailored western formal office wear",
            slot_name="bottom",
            occasion_slug="office",
            gender="women",
            anchor_colour="black",
            seen_ids=set(),
            seen_prod_colour=set(),
            retriever=retriever,
            budget_remaining=None,
            pairing_stats=None,
            anchor_class="western_top",
        )
        assert winner is None

    def test_fallback_does_not_fire_when_first_pass_already_has_a_survivor(self) -> None:
        """Never fires to override a legitimately non-empty gated result —
        only a genuinely EMPTY first pass triggers the retry."""

        class _RetrieverWithGoodFirstPass:
            def __init__(self) -> None:
                self.calls: list[dict] = []

            def search(self, query, top_k=20, filters=None):
                self.calls.append({"query": query, "top_k": top_k, "filters": filters})
                return [_western_trouser(article_id="FIRSTPASS1")]

        retriever = _RetrieverWithGoodFirstPass()
        winner = _find_best_candidate(
            query="trousers pants tailored western formal office wear",
            slot_name="bottom",
            occasion_slug="office",
            gender="women",
            anchor_colour="black",
            seen_ids=set(),
            seen_prod_colour=set(),
            retriever=retriever,
            budget_remaining=None,
            pairing_stats=None,
            anchor_class="western_top",
        )
        assert winner is not None
        assert winner["article_id"] == "FIRSTPASS1"
        assert len(retriever.calls) == 1, "must not issue a second retrieval call"

    def test_fallback_does_not_fire_for_non_office_occasion(self) -> None:
        """Casual is not a WESTERN_REGISTER occasion — the fallback must
        never fire there even if the first pass is empty."""
        retriever = _CallRecordingAdversarialRetriever(second_pass_items=[_western_trouser()])
        winner = _find_best_candidate(
            query="trousers jeans skirt casual",
            slot_name="bottom",
            occasion_slug="casual",
            gender="women",
            anchor_colour="black",
            seen_ids=set(),
            seen_prod_colour=set(),
            retriever=retriever,
            budget_remaining=None,
            pairing_stats=None,
            anchor_class="western_top",
        )
        # First pass returns only the (western-classified, non-office-gated)
        # set item, which IS still rejected by the multi-piece-set gate
        # regardless of occasion — so winner is None, and the fallback must
        # NOT have fired (only 1 retriever call).
        assert winner is None
        assert len(retriever.calls) == 1

    def test_fallback_does_not_fire_for_non_bottom_slot(self) -> None:
        retriever = _CallRecordingAdversarialRetriever(second_pass_items=[_western_trouser()])
        winner = _find_best_candidate(
            query="jacket blazer coat cardigan formal tailored",
            slot_name="outerwear",
            occasion_slug="office",
            gender="women",
            anchor_colour="black",
            seen_ids=set(),
            seen_prod_colour=set(),
            retriever=retriever,
            budget_remaining=None,
            pairing_stats=None,
            anchor_class="western_top",
        )
        assert winner is None
        assert len(retriever.calls) == 1


class TestFindBestCandidateKidsItemRejected:
    """Mirrors TestFindBestCandidatePianoHandbagRejected — a juniors/girls item
    must never win a slot even when it's the only candidate returned and
    passes the gender filter (the exact live scenario: the catalogue's own
    gender column already says "women")."""

    def test_juniors_denim_skirt_never_selected(self) -> None:
        juniors_skirt = {
            "article_id": "JUNIOR1",
            "prod_name": "M&H Juniors Girls Blue Straight Knee Length Denim Skirts",
            "display_name": "M&H Juniors Girls Blue Straight Knee Length Denim Skirts",
            "product_type": "skirt",
            "colour": "blue",
            "gender": "women",
            "score": 0.99,
            "price_inr": 599.0,
            "store": "myntra",
            "detail_desc": "",
        }
        retriever = _FilterRecordingRetriever([juniors_skirt])
        winner = _find_best_candidate(
            query="trousers formal tailored",
            slot_name="bottom",
            occasion_slug="office",
            gender="women",
            anchor_colour="black",
            seen_ids=set(),
            seen_prod_colour=set(),
            retriever=retriever,
            budget_remaining=None,
            pairing_stats=None,
            anchor_class="western_top",
        )
        assert winner is None


# ---------------------------------------------------------------------------
# 4. gender-neutral accessory / western-marker
# ---------------------------------------------------------------------------


class TestIsGenderNeutralAccessory:
    def test_sunglasses_are_gender_neutral(self) -> None:
        assert is_gender_neutral_accessory("Sunglasses", "Aviator Sunglasses") is True

    def test_belt_and_watch_are_gender_neutral(self) -> None:
        assert is_gender_neutral_accessory("Belts", "Leather Belt") is True
        assert is_gender_neutral_accessory("Watches", "Analog Watch") is True

    def test_dupatta_is_not_gender_neutral(self) -> None:
        assert is_gender_neutral_accessory("dupatta", "Silk Dupatta") is False

    def test_handbag_is_not_gender_neutral(self) -> None:
        assert is_gender_neutral_accessory("bag", "Sling Bag") is False


class TestIsWesternMarkerItem:
    """Extends is_western_item so footwear/outerwear/unknown-class items with
    an explicit western marker are caught by ethnic-occasion gates."""

    def test_sneakers_flagged_western(self) -> None:
        assert is_western_marker_item("footwear", "White Sneakers") is True

    def test_denim_jacket_flagged_western(self) -> None:
        assert is_western_marker_item("outerwear", "Blue Denim Jacket") is True

    def test_hoodie_bomber_tshirt_flagged_western(self) -> None:
        assert is_western_marker_item("outerwear", "Black Bomber Jacket") is True
        assert is_western_marker_item("Clothing Accessories", "Grey Hoodie") is True
        assert is_western_marker_item("top", "Plain T-Shirt") is True

    def test_juttis_not_flagged_western(self) -> None:
        assert is_western_marker_item("footwear", "Embroidered Juttis") is False

    def test_ethnic_only_occasion_rejects_sneakers_via_coherence_gate(self) -> None:
        item = {"product_type": "footwear", "prod_name": "White Sneakers", "gender": "women"}
        assert is_coherent_candidate(item, "sangeet", "women", "footwear") is False

    def test_ethnic_heavy_occasion_rejects_denim_jacket_via_coherence_gate(self) -> None:
        item = {"product_type": "outerwear", "prod_name": "Blue Denim Jacket", "gender": "women"}
        assert is_coherent_candidate(item, "festive_puja", "women", "outerwear") is False


# ---------------------------------------------------------------------------
# 5. resolve_look_gender
# ---------------------------------------------------------------------------


def _gender_catalogue(article_id: str, gender: str) -> pd.DataFrame:
    return pd.DataFrame([{"article_id": article_id, "gender": gender}])


class TestResolveLookGender:
    def test_intent_gender_wins_over_everything(self) -> None:
        df = _gender_catalogue("A1", "women")
        result = resolve_look_gender(
            intent_gender="men", session_gender="women", catalogue_df=df,
            anchor_id="A1", brand_gender_default="women",
        )
        assert result == "men"

    def test_session_gender_used_when_no_intent(self) -> None:
        df = _gender_catalogue("A1", "women")
        result = resolve_look_gender(
            intent_gender=None, session_gender="men", catalogue_df=df,
            anchor_id="A1", brand_gender_default="women",
        )
        assert result == "men"

    def test_anchor_gender_used_when_no_intent_or_session(self) -> None:
        """The image-upload owned-anchor scenario: user uploads a photo with no
        text at all — gender must come from the ANCHOR's own gender column,
        not the brand default."""
        df = _gender_catalogue("MENS_SHIRT", "men")
        result = resolve_look_gender(
            intent_gender=None, session_gender=None, catalogue_df=df,
            anchor_id="MENS_SHIRT", brand_gender_default="women",
        )
        assert result == "men"

    def test_brand_default_used_when_anchor_gender_unknown(self) -> None:
        """Conservative fallback: an anchor with gender="unknown" (or missing)
        must NOT be guessed — falls through to the brand default rather than
        inventing a per-item gender."""
        df = _gender_catalogue("UNKNOWN_ITEM", "unknown")
        result = resolve_look_gender(
            intent_gender=None, session_gender=None, catalogue_df=df,
            anchor_id="UNKNOWN_ITEM", brand_gender_default="women",
        )
        assert result == "women"

    def test_brand_default_used_when_anchor_id_is_none(self) -> None:
        df = _gender_catalogue("A1", "men")
        result = resolve_look_gender(
            intent_gender=None, session_gender=None, catalogue_df=df,
            anchor_id=None, brand_gender_default="men",
        )
        assert result == "men"

    def test_mixed_brand_default_coerces_to_women(self) -> None:
        df = _gender_catalogue("A1", "unknown")
        result = resolve_look_gender(
            intent_gender=None, session_gender=None, catalogue_df=df,
            anchor_id="A1", brand_gender_default="mixed",
        )
        assert result == "women"

    def test_never_returns_unknown(self) -> None:
        df = _gender_catalogue("A1", "unknown")
        result = resolve_look_gender(
            intent_gender=None, session_gender=None, catalogue_df=df,
            anchor_id="A1", brand_gender_default="unknown",
        )
        assert result in ("men", "women")


# ---------------------------------------------------------------------------
# 6. colour_score — muted-coordinating tier (rust + navy/cream)
# ---------------------------------------------------------------------------


class TestColourScoreMutedCoordinating:
    def test_rust_and_navy_blue_score_as_harmony(self) -> None:
        score = colour_score("navy blue", "rust", "casual")
        assert score >= 0.6, f"expected harmony, got clash-range score {score}"

    def test_rust_and_cream_score_as_harmony(self) -> None:
        score = colour_score("cream", "rust", "office")
        assert score >= 0.6

    def test_primary_hue_clash_is_unaffected(self) -> None:
        """Regression guard: red vs blue must still clash in a western context —
        the muted-coordinating tier must NOT swallow this existing behaviour."""
        assert colour_score("red", "blue", "casual") == pytest.approx(0.4)

    def test_khaki_charcoal_are_neutral(self) -> None:
        assert colour_score("khaki", "rust", "casual") == pytest.approx(1.0)
        assert colour_score("charcoal", "mustard", "office") == pytest.approx(1.0)

    def test_mustard_and_olive_score_as_harmony(self) -> None:
        assert colour_score("olive", "mustard", "casual") >= 0.6


# ---------------------------------------------------------------------------
# 7. composer._find_best_candidate — gender hard filter, slot-type gate,
#    gender-neutral fallback, honest suppression
# ---------------------------------------------------------------------------


class _FilterRecordingRetriever:
    """Records the (query, top_k, filters) of every .search() call; returns a
    caller-supplied fixed candidate list regardless of query."""

    def __init__(self, items: list[dict]) -> None:
        self._items = items
        self.calls: list[dict] = []

    def search(self, query: str, top_k: int = 20, filters: dict | None = None) -> list[dict]:
        self.calls.append({"query": query, "top_k": top_k, "filters": filters})
        return list(self._items)


def _bottom_item(article_id: str = "BOTTOM1", gender: str = "women") -> dict:
    return {
        "article_id": article_id,
        "prod_name": "Stevie|100% Cotton Regular Paperbag Waist Pants",
        "display_name": "Stevie Paperbag Waist Pants",
        "product_type": "trousers",
        "colour": "black",
        "gender": gender,
        "score": 0.9,
        "price_inr": 999.0,
        "store": "myntra",
        "detail_desc": "",
    }


class TestFindBestCandidateGenderHardFilter:
    def test_gender_filter_is_passed_to_retriever(self) -> None:
        retriever = _FilterRecordingRetriever([_bottom_item()])
        _find_best_candidate(
            query="trousers jeans skirt",
            slot_name="bottom",
            occasion_slug="casual",
            gender="women",
            anchor_colour="black",
            seen_ids=set(),
            seen_prod_colour=set(),
            retriever=retriever,
            budget_remaining=None,
            pairing_stats=None,
            anchor_class="western_top",
        )
        assert retriever.calls[0]["filters"] == {"gender": "women"}
        assert retriever.calls[0]["top_k"] == 40


class TestFindBestCandidateTwoBottomsRegression:
    """Live-proven bug: the accessory slot's "bag handbag" query text-matched a
    pair of trousers ("Paperbag Waist Pants") via retrieval, and — with no
    slot-type gate — got badged "Accessory". Must now be impossible."""

    def test_paperbag_pants_never_wins_the_accessory_slot(self) -> None:
        retriever = _FilterRecordingRetriever([_bottom_item(article_id="ACCBUG")])
        winner = _find_best_candidate(
            query="handbag sling bag earrings women accessory",
            slot_name="accessory",
            occasion_slug="casual",
            gender="women",
            anchor_colour="black",
            seen_ids=set(),
            seen_prod_colour=set(),
            retriever=retriever,
            budget_remaining=None,
            pairing_stats=None,
            anchor_class="western_one_piece",
        )
        assert winner is None, "a bottom-classified item must never win an accessory slot"

    def test_paperbag_pants_still_wins_the_bottom_slot(self) -> None:
        retriever = _FilterRecordingRetriever([_bottom_item(article_id="OK1")])
        winner = _find_best_candidate(
            query="trousers jeans skirt",
            slot_name="bottom",
            occasion_slug="casual",
            gender="women",
            anchor_colour="black",
            seen_ids=set(),
            seen_prod_colour=set(),
            retriever=retriever,
            budget_remaining=None,
            pairing_stats=None,
            anchor_class="western_top",
        )
        assert winner is not None
        assert winner["article_id"] == "OK1"


class TestFindBestCandidatePianoHandbagRejected:
    def test_piano_handbag_never_selected(self) -> None:
        piano_bag = {
            "article_id": "PIANO1",
            "prod_name": "Luxury Piano Shape Handbag",
            "display_name": "Luxury Piano Shape Handbag",
            "product_type": "bag",
            "colour": "black",
            "gender": "women",
            "score": 0.99,
            "price_inr": 999.0,
            "store": "myntra",
            "detail_desc": "",
        }
        retriever = _FilterRecordingRetriever([piano_bag])
        winner = _find_best_candidate(
            query="handbag sling bag earrings women accessory",
            slot_name="accessory",
            occasion_slug="casual",
            gender="women",
            anchor_colour="black",
            seen_ids=set(),
            seen_prod_colour=set(),
            retriever=retriever,
            budget_remaining=None,
            pairing_stats=None,
            anchor_class="western_one_piece",
        )
        assert winner is None


class TestFindBestCandidateGenderNeutralFallback:
    def test_unknown_gender_sunglasses_fill_empty_accessory_slot(self) -> None:
        """Gendered search returns nothing (simulated by an empty first list);
        the narrow gender-neutral-accessory fallback should surface unisex
        sunglasses rather than suppressing the slot."""

        class _EmptyThenSunglassesRetriever:
            def __init__(self) -> None:
                self.calls = 0

            def search(self, query: str, top_k: int = 20, filters: dict | None = None) -> list[dict]:
                self.calls += 1
                if filters:
                    return []  # gendered search: nothing found
                return [
                    {
                        "article_id": "SUN1",
                        "prod_name": "Aviator Sunglasses",
                        "display_name": "Aviator Sunglasses",
                        "product_type": "Sunglasses",
                        "colour": "black",
                        "gender": "unknown",
                        "score": 0.7,
                        "price_inr": 499.0,
                        "store": "myntra",
                        "detail_desc": "",
                    }
                ]

        retriever = _EmptyThenSunglassesRetriever()
        winner = _find_best_candidate(
            query="belt watch cap men accessory",
            slot_name="accessory",
            occasion_slug="casual",
            gender="men",
            anchor_colour="black",
            seen_ids=set(),
            seen_prod_colour=set(),
            retriever=retriever,
            budget_remaining=None,
            pairing_stats=None,
            anchor_class="western_top",
        )
        assert winner is not None
        assert winner["article_id"] == "SUN1"

    def test_unknown_gender_garment_never_fills_footwear_via_fallback(self) -> None:
        """The gender-neutral fallback is accessory-only — an empty footwear
        slot must stay empty (suppressed), never filled with an unknown-gender
        shoe."""

        class _EmptyThenUnknownShoeRetriever:
            def search(self, query: str, top_k: int = 20, filters: dict | None = None) -> list[dict]:
                if filters:
                    return []
                return [
                    {
                        "article_id": "SHOE1",
                        "prod_name": "Unisex Sneakers",
                        "display_name": "Unisex Sneakers",
                        "product_type": "footwear",
                        "colour": "white",
                        "gender": "unknown",
                        "score": 0.9,
                        "price_inr": 999.0,
                        "store": "myntra",
                        "detail_desc": "",
                    }
                ]

        retriever = _EmptyThenUnknownShoeRetriever()
        winner = _find_best_candidate(
            query="sneakers flats heels casual shoes women",
            slot_name="footwear",
            occasion_slug="casual",
            gender="women",
            anchor_colour="black",
            seen_ids=set(),
            seen_prod_colour=set(),
            retriever=retriever,
            budget_remaining=None,
            pairing_stats=None,
            anchor_class="western_top",
        )
        assert winner is None


# ---------------------------------------------------------------------------
# 7b. compose_outfit — honest slot suppression payload
# ---------------------------------------------------------------------------


def _seed_catalogue_row(article_id: str) -> pd.DataFrame:
    return pd.DataFrame([{
        "article_id": article_id,
        "prod_name": "Rust Dress",
        "display_name": "Rust Dress",
        "colour_group_name": "rust",
        "product_type_name": "dress",
        "department_name": "Women",
        "index_group_name": "Ladieswear",
        "detail_desc": "",
        "image_url": None,
        "price_inr": 1999.0,
        "pdp_handle": "rust-dress",
        "store": "myntra",
        "gender": "women",
        "facets": {
            "colour_group_name": "rust", "product_type_name": "dress", "department_name": "Women",
        },
    }])


class _NoFootwearNoAccessoryRetriever:
    """Returns a blazer for the outerwear query only; nothing for footwear or
    accessory queries — models the real "women's footwear ~= 1 item" gap."""

    def search(self, query: str, top_k: int = 20, filters: dict | None = None) -> list[dict]:
        if "jacket" in query or "blazer" in query or "cardigan" in query:
            return [{
                "article_id": "OUTER1",
                "prod_name": "Black Blazer",
                "display_name": "Black Blazer",
                "product_type": "blazer",
                "colour": "black",
                "gender": "women",
                "score": 0.8,
                "price_inr": 1500.0,
                "store": "myntra",
                "detail_desc": "",
            }]
        return []


class TestSuppressedSlotsPayload:
    def test_empty_slots_recorded_as_suppressed_with_honest_reason(self) -> None:
        catalogue_df = _seed_catalogue_row("DRESS1")
        look = compose_outfit(
            catalogue_df, _NoFootwearNoAccessoryRetriever(),
            seed_article_id="DRESS1", occasion_slug="casual", gender="women",
        )
        suppressed = {s["slot"]: s["reason"] for s in look["suppressed_slots"]}
        assert "footwear" in suppressed
        assert "accessory" in suppressed
        assert suppressed["footwear"] == (
            "No women's footwear that match this look in our partner stores yet"
        )
        # outerwear WAS filled — must not appear in suppressed_slots
        assert "outerwear" not in suppressed
        # required-slot failure degrades to a suppression note, not an abort
        assert look["seed_item"] is not None
        assert any(c["_slot"] == "outerwear" for c in look["complements"])

    def test_empty_result_still_carries_suppressed_slots_key(self) -> None:
        catalogue_df = _seed_catalogue_row("DRESS2")
        look = compose_outfit(
            catalogue_df, _NoFootwearNoAccessoryRetriever(),
            seed_article_id="NOT_A_REAL_ID", occasion_slug="casual", gender="women",
        )
        assert look["suppressed_slots"] == []


# ---------------------------------------------------------------------------
# 8. compose_outfit_variants — guaranteed-distinct variants
# ---------------------------------------------------------------------------


class _ManyBottomsRetriever:
    """Returns 5 distinct bottom candidates (varying colour) for any bottom-ish
    query, and nothing for outerwear/footwear/accessory — isolates the
    guaranteed-distinct-variant behaviour to a single slot."""

    _COLOURS = ["black", "navy blue", "rust", "olive", "mustard"]

    def search(self, query: str, top_k: int = 20, filters: dict | None = None) -> list[dict]:
        if "trousers" in query or "jeans" in query or "skirt" in query:
            return [
                {
                    "article_id": f"BTM{i}",
                    "prod_name": f"Trousers {i}",
                    "display_name": f"Trousers {i}",
                    "product_type": "trousers",
                    "colour": colour,
                    "gender": "women",
                    "score": 0.9 - i * 0.01,
                    "price_inr": 999.0,
                    "store": "myntra",
                    "detail_desc": "",
                }
                for i, colour in enumerate(self._COLOURS)
            ]
        return []


def _seed_top_catalogue_row(article_id: str) -> pd.DataFrame:
    """A western_top-anchor catalogue row (unlike _seed_catalogue_row's dress,
    a top anchor gets a "bottom" slot in get_fill_slots)."""
    return pd.DataFrame([{
        "article_id": article_id,
        "prod_name": "Rust Top",
        "display_name": "Rust Top",
        "colour_group_name": "rust",
        "product_type_name": "top",
        "department_name": "Women",
        "index_group_name": "Ladieswear",
        "detail_desc": "",
        "image_url": None,
        "price_inr": 799.0,
        "pdp_handle": "rust-top",
        "store": "myntra",
        "gender": "women",
        "facets": {
            "colour_group_name": "rust", "product_type_name": "top", "department_name": "Women",
        },
    }])


class TestGuaranteedDistinctVariants:
    def test_fixed_variants_hard_exclude_base_complements(self) -> None:
        catalogue_df = _seed_top_catalogue_row("SEEDTOP")
        retriever = _ManyBottomsRetriever()
        variants = compose_outfit_variants(
            catalogue_df, retriever,
            seed_article_id="SEEDTOP", occasion_slug="casual", gender="women",
        )
        assert len(variants) >= 2, "expected at least a base + one alternate variant"
        base_ids = {c["article_id"] for c in variants[0]["complements"]}
        for variant in variants[1:]:
            variant_ids = {c["article_id"] for c in variant["complements"]}
            assert not (variant_ids & base_ids), (
                f"variant {variant.get('variant_label')} must hard-exclude the base "
                f"look's complement ids; base={base_ids} variant={variant_ids}"
            )


# ---------------------------------------------------------------------------
# 8b. Bridal accessory slot — hermetic jewellery-availability regression
# ---------------------------------------------------------------------------


def _bridal_seed_row(article_id: str) -> pd.DataFrame:
    row = _seed_catalogue_row(article_id).iloc[0].to_dict()
    row.update(
        prod_name="Red Bridal Lehenga", display_name="Red Bridal Lehenga",
        colour_group_name="red", product_type_name="lehenga",
        facets={"colour_group_name": "red", "product_type_name": "lehenga",
                "department_name": "Women"},
    )
    return pd.DataFrame([row])


def _accessory_item(article_id: str, name: str, product_type: str, score: float) -> dict:
    return {
        "article_id": article_id, "prod_name": name, "display_name": name,
        "product_type": product_type, "colour": "gold", "gender": "women",
        "score": score, "price_inr": 1499.0, "store": "myntra", "detail_desc": "",
    }


class _FamilyPoolRetriever:
    """Models the live retrieval shape behind the 2026-07-19 bridal jewellery gap: a combined
    "dupatta jewellery clutch" query is dominated by dupatta/clutch text (no jewellery in the
    window), while a jewellery-only sub-query surfaces real jewellery. Records every query."""

    def __init__(self, *, jewellery_score: float = 0.9) -> None:
        self.queries: list[str] = []
        self._jewellery_score = jewellery_score

    def search(self, query: str, top_k: int = 20, filters: dict | None = None) -> list[dict]:
        self.queries.append(query)
        words = set(query.lower().split())
        if "heels" in words:  # footwear slot: irrelevant here
            return []
        if "jewellery" in words and "dupatta" not in words and "clutch" not in words:
            return [
                _accessory_item("JEW1", "Gold Kundan Necklace Set", "necklace",
                                self._jewellery_score),
                _accessory_item("JEW2", "Gold Jhumka Earrings", "earrings", 0.5),
            ]
        if "dupatta" in words and "jewellery" not in words:
            return [_accessory_item("DUP1", "Red Bridal Dupatta", "dupatta", 0.6)]
        if "clutch" in words and "jewellery" not in words:
            return [_accessory_item("CLU1", "Gold Embellished Clutch", "clutch", 0.55)]
        # The combined query: only the lexically dominant families come back.
        return [_accessory_item("DUP1", "Red Bridal Dupatta", "dupatta", 0.6),
                _accessory_item("CLU1", "Gold Embellished Clutch", "clutch", 0.55)]


class _JewelleryOnlyRetriever(_FamilyPoolRetriever):
    def search(self, query: str, top_k: int = 20, filters: dict | None = None) -> list[dict]:
        return [
            c for c in super().search(query, top_k, filters)
            if c["article_id"].startswith("JEW")
        ]


class TestBridalAccessorySlotHermetic:
    """Deterministic, index-free guard for the bridal jewellery gap (replaces the 105 s
    real-index sampling as the always-on backend check; the broad statistical check lives in
    the eval job, see TestOfflineRealIndexCompositionEvidence)."""

    @staticmethod
    def _accessory(look: dict) -> dict | None:
        return next((c for c in look["complements"] if c["_slot"] == "accessory"), None)

    def test_jewellery_pool_is_requested_separately_for_bridal_anchor(self) -> None:
        retriever = _FamilyPoolRetriever()
        look = compose_outfit(
            _bridal_seed_row("BRIDE1"), retriever,
            seed_article_id="BRIDE1", occasion_slug="wedding_guest", gender="women",
        )
        # Root cause was the pool never containing jewellery: a jewellery-only sub-query must
        # be issued (the combined query alone returns zero jewellery in this fixture).
        assert any(
            "jewellery" in q.split() and "dupatta" not in q.split() and "clutch" not in q.split()
            for q in retriever.queries
        ), f"no jewellery-only accessory sub-query issued: {retriever.queries}"
        assert self._accessory(look) is not None

    def test_composer_selects_jewellery_when_it_is_the_best_accessory_candidate(self) -> None:
        look = compose_outfit(
            _bridal_seed_row("BRIDE2"), _FamilyPoolRetriever(jewellery_score=0.95),
            seed_article_id="BRIDE2", occasion_slug="wedding_guest", gender="women",
        )
        accessory = self._accessory(look)
        assert accessory is not None
        assert accessory["article_id"] in {"JEW1", "JEW2"}, accessory

    def test_jewellery_only_pool_fills_the_accessory_slot(self) -> None:
        look = compose_outfit(
            _bridal_seed_row("BRIDE3"), _JewelleryOnlyRetriever(),
            seed_article_id="BRIDE3", occasion_slug="wedding_guest", gender="women",
        )
        accessory = self._accessory(look)
        assert accessory is not None and accessory["article_id"].startswith("JEW")

    @staticmethod
    def _colour_matched_dupatta_pool() -> _FamilyPoolRetriever:
        """Jewellery retrieved with a LOW score; a colour-matched dupatta with a high one."""

        class _Pool(_FamilyPoolRetriever):
            def search(self, query: str, top_k: int = 20, filters: dict | None = None) -> list[dict]:
                out = super().search(query, top_k, filters)
                for c in out:
                    if c["article_id"] == "DUP1":
                        c.update(colour="red", score=0.03)
                    elif c["article_id"] == "CLU1":
                        c.update(score=0.03)
                    elif c["article_id"].startswith("JEW"):
                        c.update(colour="gold", score=0.01)
                return out

        return _Pool()

    def test_real_jewellery_beats_a_colour_matched_dupatta(self) -> None:
        """Root cause of 0/30 on the real index: the slot score is ~0.2 + 0.3 * colour, so a
        colour-matched dupatta out-scored every jewellery piece. Fails with the bonus off."""
        look = compose_outfit(
            _bridal_seed_row("BRIDE4"), self._colour_matched_dupatta_pool(),
            seed_article_id="BRIDE4", occasion_slug="wedding_guest", gender="women",
        )
        accessory = self._accessory(look)
        assert accessory is not None and accessory["article_id"].startswith("JEW"), accessory

    def test_without_the_bonus_the_colour_matched_dupatta_wins(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Control for the test above: proves the fixture really reproduces the old loss."""
        monkeypatch.setattr("src.agents.outfit.composer.BRIDAL_JEWELLERY_BONUS", 0.0)
        look = compose_outfit(
            _bridal_seed_row("BRIDE5"), self._colour_matched_dupatta_pool(),
            seed_article_id="BRIDE5", occasion_slug="wedding_guest", gender="women",
        )
        accessory = self._accessory(look)
        assert accessory is not None and accessory["article_id"] == "DUP1", accessory

    @pytest.mark.parametrize(
        ("slot", "anchor_class", "occasion", "gender", "product_type", "name", "expected"),
        [
            ("accessory", "ethnic_one_piece", "wedding_guest", "women", "Necklace Sets",
             "Kundan Polki Necklace Set", True),
            ("accessory", "ethnic_one_piece", "sangeet", "women", "earrings", "Gold Jhumka", True),
            ("accessory", "ethnic_one_piece", "reception", "women", "Jewellery",
             "Gold Plated Maang Tikka", True),
            ("accessory", "ethnic_one_piece", "wedding_guest", "women", "Bangles",
             "Traditional Bridal Chooda", True),
            ("accessory", "ethnic_one_piece", "wedding_guest", "women", "Nose Ring",
             "Pearl Nath", True),
            # MED-1: hair ornaments, belts, brooches, cufflinks, rings, anklets are not bridal
            # jewellery (6/30 'after' picks were a 'Jada Billa / Hair Accessory').
            ("accessory", "ethnic_one_piece", "wedding_guest", "women", "jewellery",
             "Antique Ruby Green Jada Billa/ Hair Accessory", False),
            ("accessory", "ethnic_one_piece", "wedding_guest", "women", "Hair Accessories",
             "Gold Hair Band", False),
            ("accessory", "ethnic_one_piece", "wedding_guest", "women", "jewellery",
             "Kundan Waist Belt Kamarbandh", False),
            ("accessory", "ethnic_one_piece", "wedding_guest", "women", "jewellery",
             "Pearl Brooch", False),
            ("accessory", "ethnic_one_piece", "wedding_guest", "women", "jewellery",
             "Silver Key Ring", False),
            ("accessory", "ethnic_one_piece", "wedding_guest", "women", "jewellery",
             "Gold Anklet Payal", False),
            # MED-2: never for a men's look, and never a men's cufflink/brooch.
            ("accessory", "ethnic_one_piece", "wedding_guest", "men", "Necklace",
             "Gold Chain Necklace", False),
            ("accessory", "ethnic_one_piece", "wedding_guest", "men", "Cufflinks",
             "Gold Cufflink Brooch Set", False),
            # MED-3: hampers, gift sets, boxes and kits that merely mention jewellery.
            ("accessory", "ethnic_one_piece", "wedding_guest", "women", "Hampers",
             "Bridal Gift Box with Necklace and Earrings", False),
            ("accessory", "ethnic_one_piece", "wedding_guest", "women", "Hampers",
             "Wedding Hamper with Earrings", False),
            ("accessory", "ethnic_one_piece", "wedding_guest", "women", "jewellery",
             "Necklace Gift Set", False),
            ("accessory", "ethnic_one_piece", "wedding_guest", "women", "jewellery",
             "Earrings Combo Pack of 3", False),
            ("accessory", "ethnic_one_piece", "wedding_guest", "women", "jewellery",
             "DIY Jewellery Making Kit Necklace", False),
            ("accessory", "ethnic_one_piece", "wedding_guest", "women", "jewellery",
             "Necklace Organiser Box", False),
            # Veto: a "Bangle Box" is a non-garment typed jewellery, never a pick.
            ("accessory", "ethnic_one_piece", "wedding_guest", "women", "bangle",
             "Red Velvet Embroidered Bangle Box", False),
            ("accessory", "ethnic_one_piece", "wedding_guest", "women", "dupatta",
             "Red Dupatta", False),
            ("accessory", "ethnic_one_piece", "wedding_guest", "women", "bag",
             "Gold Clutch", False),
            ("accessory", "ethnic_one_piece", "office", "women", "necklace",
             "Pendant Necklace", False),
            ("accessory", "western_top", "wedding_guest", "women", "necklace",
             "Gold Necklace", False),
            ("footwear", "ethnic_one_piece", "wedding_guest", "women", "necklace",
             "Gold Necklace", False),
        ],
    )
    def test_bridal_jewellery_pick_predicate(
        self, slot: str, anchor_class: str, occasion: str, gender: str, product_type: str,
        name: str, expected: bool,
    ) -> None:
        from src.agents.outfit.composer import _is_bridal_jewellery_pick

        item = {"product_type": product_type, "prod_name": name}
        assert _is_bridal_jewellery_pick(slot, anchor_class, occasion, gender, item) is expected

    @staticmethod
    def _near_tied_jewellery_pool() -> object:
        """Eight colourless bridal pieces from 4 stores with near-identical retrieval scores,
        plus a dupatta and a hair ornament that must never be picked for variety."""

        class _Pool:
            def __init__(self) -> None:
                self.queries: list[str] = []

            def search(self, query: str, top_k: int = 20, filters: dict | None = None) -> list[dict]:
                self.queries.append(query)
                words = set(query.lower().split())
                if "heels" in words:
                    return []
                items = [
                    {**_accessory_item(f"J{i}", f"Kundan Necklace Set {i}", "Necklace Sets",
                                       0.01 + i * 1e-4),
                     "colour": None, "store": f"store{i % 4}"}
                    for i in range(8)
                ]
                items.append({**_accessory_item("H1", "Gold Jada Billa Hair Accessory", "jewellery",
                                                0.05), "colour": None})
                items.append(_accessory_item("DUP1", "Red Bridal Dupatta", "dupatta", 0.05))
                return items

        return _Pool()

    def _picked_ids(self, anchor_ids: list[str]) -> list[str]:
        out = []
        for aid in anchor_ids:
            look = compose_outfit(
                _bridal_seed_row(aid), self._near_tied_jewellery_pool(),
                seed_article_id=aid, occasion_slug="wedding_guest", gender="women",
            )
            acc = self._accessory(look)
            assert acc is not None
            out.append(acc["article_id"])
        return out

    def test_different_anchors_spread_across_near_tied_jewellery(self) -> None:
        picks = self._picked_ids([f"BRIDE_{i}" for i in range(12)])
        assert all(p.startswith("J") for p in picks), picks  # never a non-family item
        assert len(set(picks)) >= 4, picks

    def test_same_anchor_always_gets_the_same_piece(self) -> None:
        assert self._picked_ids(["BRIDE_X"] * 3) == self._picked_ids(["BRIDE_X"]) * 3

    # -- process-level cache of the fixed bridal pool sub-queries ------------------------------

    @staticmethod
    def _counting_retriever() -> object:
        class _R:
            def __init__(self) -> None:
                self.calls: list[tuple[str, tuple]] = []

            def search(self, query: str, top_k: int = 20, filters: dict | None = None) -> list[dict]:
                self.calls.append((query, tuple(sorted((filters or {}).items()))))
                return [_accessory_item("J1", "Kundan Necklace Set", "Necklace Sets", 0.01)]

        return _R()

    def test_pool_cache_hit_returns_identical_candidates_without_a_search(self) -> None:
        from src.agents.outfit.composer import BRIDAL_JEWELLERY_POOL_QUERIES, _cached_pool_search

        r = self._counting_retriever()
        q = BRIDAL_JEWELLERY_POOL_QUERIES[0]
        first = _cached_pool_search(r, q, 40, {"gender": "women"})
        second = _cached_pool_search(r, q, 40, {"gender": "women"})
        assert first == second and len(r.calls) == 1

    def test_pool_cache_returns_copies_callers_cannot_poison(self) -> None:
        from src.agents.outfit.composer import BRIDAL_JEWELLERY_POOL_QUERIES, _cached_pool_search

        r = self._counting_retriever()
        q = BRIDAL_JEWELLERY_POOL_QUERIES[0]
        first = _cached_pool_search(r, q, 40, {"gender": "women"})
        first[0]["_slot"] = "accessory"
        first.append({"article_id": "X"})
        again = _cached_pool_search(r, q, 40, {"gender": "women"})
        assert len(again) == 1 and "_slot" not in again[0]

    @pytest.mark.parametrize(
        "other",
        [
            {"gender": "men"},
            {"gender": "women", "price_max": 5000.0},
        ],
    )
    def test_pool_cache_misses_on_a_different_filter_or_budget(self, other: dict) -> None:
        from src.agents.outfit.composer import BRIDAL_JEWELLERY_POOL_QUERIES, _cached_pool_search

        r = self._counting_retriever()
        q = BRIDAL_JEWELLERY_POOL_QUERIES[0]
        _cached_pool_search(r, q, 40, {"gender": "women"})
        _cached_pool_search(r, q, 40, other)
        assert len(r.calls) == 2

    def test_pool_cache_misses_on_a_different_query_k_or_store_view(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.agents.outfit.composer import BRIDAL_JEWELLERY_POOL_QUERIES, _cached_pool_search

        r = self._counting_retriever()
        f = {"gender": "women"}
        monkeypatch.delenv("INCLUDE_NON_PUBLIC_STORES", raising=False)
        _cached_pool_search(r, BRIDAL_JEWELLERY_POOL_QUERIES[0], 40, f)
        _cached_pool_search(r, BRIDAL_JEWELLERY_POOL_QUERIES[1], 40, f)
        _cached_pool_search(r, BRIDAL_JEWELLERY_POOL_QUERIES[0], 60, f)
        monkeypatch.setenv("INCLUDE_NON_PUBLIC_STORES", "1")
        _cached_pool_search(r, BRIDAL_JEWELLERY_POOL_QUERIES[0], 40, f)
        assert len(r.calls) == 4

    def test_pool_cache_is_keyed_by_index_identity(self) -> None:
        """Swapping the index (a new retriever object) must miss; the old one is not kept alive."""
        import gc
        import weakref

        from src.agents.outfit.composer import BRIDAL_JEWELLERY_POOL_QUERIES, _cached_pool_search

        q = BRIDAL_JEWELLERY_POOL_QUERIES[0]
        old, new = self._counting_retriever(), self._counting_retriever()
        _cached_pool_search(old, q, 40, {"gender": "women"})
        _cached_pool_search(new, q, 40, {"gender": "women"})
        assert len(old.calls) == 1 and len(new.calls) == 1
        ref = weakref.ref(old)
        del old
        gc.collect()
        assert ref() is None

    def test_pool_cache_does_not_share_entries_with_a_wrapping_retriever(self) -> None:
        """MED-1: a wrapper with its own search (like _BiasedRetriever, which also has a
        `_retriever` attribute) must not be cached under the wrapped retriever's key."""
        from src.agents.outfit.composer import BRIDAL_JEWELLERY_POOL_QUERIES, _cached_pool_search

        plain = self._counting_retriever()

        class _Wrapper:
            def __init__(self, inner: object) -> None:
                self._retriever = inner
                self.calls = 0

            def search(self, query: str, top_k: int = 20, filters: dict | None = None) -> list[dict]:
                self.calls += 1
                return [_accessory_item("BIASED", "Biased Necklace", "Necklace Sets", 0.01)]

        q = BRIDAL_JEWELLERY_POOL_QUERIES[0]
        biased = _Wrapper(plain)
        got_biased = _cached_pool_search(biased, q, 40, {"gender": "women"})
        got_plain = _cached_pool_search(plain, q, 40, {"gender": "women"})
        assert biased.calls == 1 and len(plain.calls) == 1
        assert got_biased[0]["article_id"] == "BIASED" and got_plain[0]["article_id"] == "J1"

    def test_pool_cache_is_shared_through_the_per_compose_memo(self) -> None:
        from src.agents.outfit.composer import (
            BRIDAL_JEWELLERY_POOL_QUERIES,
            _cached_pool_search,
            _SearchMemo,
        )

        plain = self._counting_retriever()
        q = BRIDAL_JEWELLERY_POOL_QUERIES[0]
        _cached_pool_search(_SearchMemo(plain), q, 40, {"gender": "women"})
        _cached_pool_search(plain, q, 40, {"gender": "women"})
        assert len(plain.calls) == 1

    @pytest.mark.parametrize("env", ["HYGIENE_RETYPE", "HYGIENE_GENDER_FIX"])
    def test_pool_cache_misses_when_a_hygiene_switch_flips(
        self, env: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """MED-3: HybridRetriever.search depends on the hygiene switches, so must the key."""
        from src.agents.outfit.composer import BRIDAL_JEWELLERY_POOL_QUERIES, _cached_pool_search

        r = self._counting_retriever()
        q = BRIDAL_JEWELLERY_POOL_QUERIES[0]
        monkeypatch.delenv(env, raising=False)
        _cached_pool_search(r, q, 40, {"gender": "women"})
        monkeypatch.setenv(env, "0")
        _cached_pool_search(r, q, 40, {"gender": "women"})
        assert len(r.calls) == 2

    def test_over_budget_bridal_jewellery_is_never_picked(self) -> None:
        """MED-2: the bonus must not bypass the budget gate. The look's seed costs 1,999 (the
        hermetic anchor); with a 4,000 budget a 9,000 necklace set cannot be afforded, an
        affordable piece can."""

        class _Pool:
            def search(self, query: str, top_k: int = 20, filters: dict | None = None) -> list[dict]:
                if "heels" in query.lower().split():
                    return []
                dear = {**_accessory_item("DEAR", "Kundan Necklace Set", "Necklace Sets", 0.05),
                        "colour": None, "price_inr": 9000.0}
                cheap = {**_accessory_item("CHEAP", "Plain Necklace Set", "Necklace Sets", 0.001),
                         "colour": None, "price_inr": 400.0}
                return [dear, cheap]

        look = compose_outfit(
            _bridal_seed_row("BRIDE_BUDGET"), _Pool(), seed_article_id="BRIDE_BUDGET",
            occasion_slug="wedding_guest", gender="women", budget_inr=4000.0,
        )
        acc = self._accessory(look)
        assert acc is not None and acc["article_id"] == "CHEAP", acc
        assert (look.get("budget_total_inr") or 0) <= 4000.0

    def test_compose_twice_issues_each_pool_query_once(self) -> None:
        from src.agents.outfit.composer import BRIDAL_JEWELLERY_POOL_QUERIES

        pool = self._near_tied_jewellery_pool()
        for aid in ("BRIDE_A", "BRIDE_B"):
            compose_outfit(
                _bridal_seed_row(aid), pool, seed_article_id=aid,
                occasion_slug="wedding_guest", gender="women",
            )
        for q in BRIDAL_JEWELLERY_POOL_QUERIES:
            assert pool.queries.count(q) == 1, (q, pool.queries)

    def test_pool_queries_are_budget_independent_so_budgeted_looks_hit_the_cache(self) -> None:
        """A budget must not make the fixed pool queries miss (price_max varies per request);
        the budget gate still filters every candidate afterwards."""
        from src.agents.outfit.composer import BRIDAL_JEWELLERY_POOL_QUERIES

        pool = self._near_tied_jewellery_pool()
        for aid, budget in (("BRIDE_C", 9000.0), ("BRIDE_D", 12000.0), ("BRIDE_E", 7777.0)):
            compose_outfit(
                _bridal_seed_row(aid), pool, seed_article_id=aid,
                occasion_slug="wedding_guest", gender="women", budget_inr=budget,
            )
        for q in BRIDAL_JEWELLERY_POOL_QUERIES:
            assert pool.queries.count(q) <= 1, (q, pool.queries.count(q))

    def test_kids_item_never_gets_the_bonus(self) -> None:
        from src.agents.outfit.composer import _is_bridal_jewellery_pick

        item = {"product_type": "Necklace Sets", "prod_name": "Girls Kids Necklace Set"}
        assert _is_bridal_jewellery_pick(
            "accessory", "ethnic_one_piece", "wedding_guest", "women", item
        ) is False

    def test_mens_pathani_anchor_never_gets_a_jewellery_bonus(self) -> None:
        """MED-2 end to end: a men's one-piece ethnic anchor on wedding_guest keeps the
        pre-fix accessory choice (the jewellery pick is not boosted over a better-scored one)."""
        from src.agents.outfit import composer

        item = {"product_type": "Necklace", "prod_name": "Kundan Necklace Set", "gender": "men"}
        assert composer._is_bridal_jewellery_pick(
            "accessory", "ethnic_one_piece", "wedding_guest", "men", item
        ) is False


# ---------------------------------------------------------------------------
# 9. Offline real-index composition checks (requires_index)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def _unified_index() -> tuple:
    from src.retrieval.dense_search import DenseRetriever
    from src.retrieval.hybrid_search import HybridRetriever
    from src.retrieval.sparse_search import SparseRetriever

    config = {
        "retrieval": {
            "dense_model": "sentence-transformers/all-MiniLM-L6-v2",
            "dense_dim": 384,
            "rrf_k": 60,
            "top_k": 50,
            "final_k": 10,
            "store_diversity": 0.2,
        },
    }
    dense = DenseRetriever.load(config, UNIFIED_DIR)
    sparse = SparseRetriever.load(config, UNIFIED_DIR)
    catalogue_df = pd.read_parquet(UNIFIED_DIR / "catalogue.parquet")
    retriever = HybridRetriever(dense, sparse, catalogue_df, config)
    return retriever, catalogue_df


def _find_article_id(catalogue_df: pd.DataFrame, gender: str, product_type: str, colour: str | None = None) -> str:
    def _pt(f: object) -> str | None:
        return f.get("product_type_name") if isinstance(f, dict) else None

    def _col(f: object) -> str | None:
        return f.get("colour_group_name") if isinstance(f, dict) else None

    pt_series = catalogue_df["facets"].apply(_pt)
    mask = (catalogue_df["gender"] == gender) & (pt_series.str.lower() == product_type.lower())
    if colour is not None:
        col_series = catalogue_df["facets"].apply(_col)
        mask &= col_series.str.lower() == colour.lower()
    matches = catalogue_df.loc[mask, "article_id"]
    assert not matches.empty, f"no fixture item found for gender={gender} pt={product_type} colour={colour}"
    return str(matches.iloc[0])


@pytest.mark.requires_index
class TestOfflineRealIndexCompositionEvidence:
    """Prints the actual composed looks as evidence per the VERIFY spec."""

    def test_office_look_for_women_black_top_anchor(self, _unified_index: tuple) -> None:
        retriever, catalogue_df = _unified_index
        anchor_id = _find_article_id(catalogue_df, "women", "top", "Black")
        look = compose_outfit(
            catalogue_df, retriever,
            seed_article_id=anchor_id, occasion_slug="office", gender="women",
        )
        print("\n=== office look for women (black top anchor) ===")
        print("seed:", look["seed_item"]["prod_name"], look["seed_item"]["gender"])
        for c in look["complements"]:
            print(" complement:", c["_slot"], "|", c["prod_name"], "|", c["product_type"], "|", c["gender"])
        print("suppressed_slots:", look["suppressed_slots"])

        assert look["seed_item"] is not None
        for c in look["complements"]:
            assert c["gender"] == "women", f"non-women complement leaked in: {c}"
            # S5 fix: live-proven bug — a "M&H Juniors Girls ... Denim Skirts"
            # item (catalogue gender="women") filled an office look's bottom
            # slot. No complement in ANY slot should carry a juniors/kids marker.
            assert not is_kids_item(c.get("prod_name") or ""), (
                f"juniors/kids item leaked into an adult office look: {c}"
            )
        bottom = next((c for c in look["complements"] if c["_slot"] == "bottom"), None)
        if bottom is not None:
            pt_name = (bottom.get("product_type") or "").lower()
            name = (bottom.get("prod_name") or "").lower()
            assert "skirt" not in pt_name and "skirt" not in name, (
                f"office bottom must be trousers-like, not a skirt: {bottom}"
            )
        footwear = next((c for c in look["complements"] if c["_slot"] == "footwear"), None)
        if footwear is None:
            suppressed = {s["slot"] for s in look["suppressed_slots"]}
            assert "footwear" in suppressed, "empty footwear slot must be recorded as suppressed"

    def test_mens_casual_look_all_complements_men(self, _unified_index: tuple) -> None:
        retriever, catalogue_df = _unified_index
        anchor_id = _find_article_id(catalogue_df, "men", "shirt")
        look = compose_outfit(
            catalogue_df, retriever,
            seed_article_id=anchor_id, occasion_slug="casual", gender="men",
        )
        print("\n=== men's casual look (shirt anchor) ===")
        print("seed:", look["seed_item"]["prod_name"], look["seed_item"]["gender"])
        for c in look["complements"]:
            print(" complement:", c["_slot"], "|", c["prod_name"], "|", c["product_type"], "|", c["gender"])

        assert look["seed_item"] is not None
        assert look["complements"], "expected at least one complement"
        for c in look["complements"]:
            assert c["gender"] == "men", f"non-men complement leaked in: {c}"

    def test_sangeet_look_no_sneaker_or_denim(self, _unified_index: tuple) -> None:
        retriever, catalogue_df = _unified_index
        anchor_id = _find_article_id(catalogue_df, "women", "kurta")
        look = compose_outfit(
            catalogue_df, retriever,
            seed_article_id=anchor_id, occasion_slug="sangeet", gender="women",
        )
        print("\n=== sangeet look (kurta anchor) ===")
        print("seed:", look["seed_item"]["prod_name"], look["seed_item"]["gender"])
        for c in look["complements"]:
            print(" complement:", c["_slot"], "|", c["prod_name"], "|", c["product_type"], "|", c["gender"])

        assert look["seed_item"] is not None
        for c in look["complements"]:
            text = ((c.get("prod_name") or "") + " " + (c.get("product_type") or "")).lower()
            assert "sneaker" not in text and "denim" not in text, f"western marker leaked: {c}"
            assert c["gender"] == "women"

    def test_baraat_wedding_guest_look_no_loungewear_leak(self, _unified_index: tuple) -> None:
        """2026-07-31 fix: reproduces "baraat outfit for men" (occasion maps
        to wedding_guest per intent_parser._OCCASION_MAP) via compose_outfit
        directly, the same path the live bug went through. Before gate 6
        (coherence.is_coherent_candidate), classify_anchor's bare "pyjama"
        ETHNIC_BOTTOM_KEYWORDS match let "Men Solid Multicolor Top & Pyjama
        Set" (product_type_name="nightwear") into the bottom slot."""
        from src.catalogue.cleaning import is_loungewear_text

        retriever, catalogue_df = _unified_index
        anchor_id = _find_article_id(catalogue_df, "men", "kurta")
        look = compose_outfit(
            catalogue_df, retriever,
            seed_article_id=anchor_id, occasion_slug="wedding_guest", gender="men",
        )
        print("\n=== baraat/wedding_guest look for men (kurta anchor) ===")
        print("seed:", look["seed_item"]["prod_name"], look["seed_item"]["gender"])
        for c in look["complements"]:
            print(" complement:", c["_slot"], "|", c["prod_name"], "|", c["product_type"], "|", c["gender"])

        assert look["seed_item"] is not None
        leaked = [
            c for c in look["complements"]
            if is_loungewear_text(c.get("prod_name") or c.get("display_name") or "")
        ]
        assert not leaked, f"loungewear item(s) leaked into baraat/wedding_guest look: {leaked}"

    def test_three_variants_pairwise_disjoint_complements(self, _unified_index: tuple) -> None:
        """S6 fix: EVERY pair of variants (not just base-vs-alternate) must have
        disjoint complement id sets.

        Live-proven regression: for this exact anchor, "Colour story" and
        "Dressier" both independently excluded only the BASE look's complement
        ids, so when the alternate-colour candidate pool for a slot had just
        ONE non-base option, both biased variants converged on the identical
        pair of items ("Van Heusen ... Navy Blue ... Blazer" + "White Sculpted
        Cat Crossbody Bag") — a duplicate `_is_distinct_look(variant, base)`
        never caught because it only ever compared each variant to the base,
        never to each other. This test previously only asserted variant-i !=
        base (i==0), which is exactly the gap that let the live duplicate
        through; it now asserts full pairwise disjointness.
        """
        retriever, catalogue_df = _unified_index
        anchor_id = _find_article_id(catalogue_df, "women", "top", "Black")
        variants = compose_outfit_variants(
            catalogue_df, retriever,
            seed_article_id=anchor_id, occasion_slug="casual", gender="women",
        )
        print(f"\n=== variants ({len(variants)}) ===")
        id_sets = []
        for v in variants:
            ids = {c["article_id"] for c in v.get("complements", [])}
            print(v.get("variant_label"), sorted(ids))
            id_sets.append(ids)

        assert len(variants) >= 1
        for i in range(len(id_sets)):
            for j in range(i + 1, len(id_sets)):
                overlap = id_sets[i] & id_sets[j]
                assert not overlap, (
                    f"variant {i} ({variants[i].get('variant_label')}) and variant {j} "
                    f"({variants[j].get('variant_label')}) must have disjoint complement "
                    f"ids, overlap={overlap}"
                )

    @pytest.mark.requires_full_index
    def test_bridal_jewellery_family_pool_is_populated_on_real_index(
        self, _unified_index: tuple, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Deterministic, ~1 s real-index form of the 2026-07-19 root-cause check.

        The defect was a retrieval-POOL defect: the combined bridal accessory query returned 0
        jewellery in its top-40 window. The fix issues one sub-query per accessory family. This
        asserts that mechanism on the real index with no sampling: the slot's own query splits
        into a jewellery sub-query, and that sub-query's top-40 (gender-filtered, as the composer
        issues it) holds genuine jewellery. Measured 2026-11-16 on the local copy of the unified
        index: 28/40 (the combined query: 0/40); threshold is 10/40, a ~2.8x margin.
        """
        retriever, _ = _unified_index
        query = "dupatta jewellery clutch ethnic accessory"  # ethnic_one_piece accessory slot
        sub_queries = split_accessory_query_by_family(query)
        jewellery_queries = [q for q in sub_queries if "jewellery" in q.split()]
        assert jewellery_queries, f"no jewellery sub-query produced from {query!r}: {sub_queries}"
        hits = retriever.search(jewellery_queries[0], top_k=40, filters={"gender": "women"})
        jewellery = [
            h for h in hits
            if any(
                w in ((h.get("product_type") or "") + " " + (h.get("prod_name") or "")).lower()
                for w in ("necklace", "earring", "jhumka", "choker", "bangle", "jewel")
            )
        ]
        assert len(jewellery) >= 10, (
            f"jewellery sub-query surfaced only {len(jewellery)}/{len(hits)} jewellery hits"
        )

    def test_bridal_accessory_slot_fills_for_fixed_anchors(
        self, _unified_index: tuple, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One fixed anchor per bridal product type (first public women's article_id in sorted
        order, so the choice is deterministic and independent of any RNG): the accessory slot
        must fill. Deliberately does NOT assert a jewellery win: on the real index jewellery
        wins the slot rarely (2/30 and 3/200 on two samples, one distinct "Bangle Box" item
        in all 3 of the second) so a per-anchor win assertion would encode a fluke. The
        win-rate evidence is the eval_statistical test below."""
        from src.config.store_registry import public_stores

        monkeypatch.delenv("INCLUDE_NON_PUBLIC_STORES", raising=False)
        retriever, catalogue_df = _unified_index
        product_types = catalogue_df["facets"].apply(
            lambda f: ((f.get("product_type_name") if isinstance(f, dict) else "") or "").lower()
        )
        public = catalogue_df["store"].str.lower().isin(public_stores())
        for ptype in ("lehenga", "saree", "anarkali"):
            rows = catalogue_df[
                (catalogue_df["gender"] == "women") & (product_types == ptype) & public
            ]
            assert not rows.empty, f"no public women's {ptype} anchors in the index"
            seed_id = str(sorted(rows["article_id"].astype(str))[0])
            look = compose_outfit(
                catalogue_df, retriever,
                seed_article_id=seed_id, occasion_slug="wedding_guest", gender="women",
                brand_gender_default="women",
            )
            accessory = next(
                (c for c in look.get("complements", []) if c.get("_slot") == "accessory"), None
            )
            assert accessory is not None, f"accessory slot empty for {ptype} anchor {seed_id}"

    @pytest.mark.eval_statistical
    @pytest.mark.requires_full_index
    def test_bridal_wedding_look_has_a_real_shot_at_jewellery(
        self, _unified_index: tuple, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """2026-07-19 bridal jewellery gap fix — root-cause regression test.

        Live-proven bug: a "complete bridal wedding look" composition (lehenga/
        saree/anarkali anchor -> ethnic_one_piece -> single "accessory" slot
        shared by dupatta/clutch/jewellery) NEVER surfaced a jewellery item
        across 3 live phrasing variants, despite 18,796 real jewellery rows in
        the unified catalogue — because the combined accessory retrieval query
        ("dupatta jewellery clutch ethnic accessory") let dupatta/clutch
        vocabulary crowd every jewellery candidate out of the retrieval window
        entirely (see composer._find_best_candidate / slots.
        split_accessory_query_by_family for the mechanism).

        This test composes several independent wedding_guest looks and asserts
        jewellery wins the accessory slot at least once — a real, non-zero shot,
        not a guarantee it always wins (dupatta/clutch remain legitimate,
        frequently-correct choices too).

        V3b (public-only serving) fixture fix, measured on the real index: the
        previous loop passed seed_article_id=None and "excluded" each prior
        seed, but every one of the 12 trials composed around the SAME seed (the
        exclusion never changed which anchor was picked), so the trials were
        not independent. Its single jewellery hit came from a NON-public seed
        (bhasinbrothers) and non-public complements (myntra), i.e. the test
        depended on stores users never see; with only public stores the same
        loop gives 0/12. The retriever and composer were not changed: over 60
        distinct public lehenga/saree/anarkali seeds the accessory slot is won
        by jewellery 2 times with the public filter and 0 times with it off.
        So each trial now uses its own explicit PUBLIC women's ethnic anchor
        (deterministic sample, random_state=42) and the public-only serving
        mode is pinned, which is what users get. The assertion is unchanged.

        2026-12-17: the composer gap is fixed (composer.BRIDAL_JEWELLERY_BONUS); the xfail(strict)
        from PR #153 is removed. Measured on these 30 seeds: real jewellery 0/30 before, 30/30
        after (scripts/bridal_jewellery_hit_rate.py, reports/bridal-jewellery/).
        """
        from src.config.store_registry import public_stores

        monkeypatch.delenv("INCLUDE_NON_PUBLIC_STORES", raising=False)
        retriever, catalogue_df = _unified_index
        product_types = catalogue_df["facets"].apply(
            lambda f: ((f.get("product_type_name") if isinstance(f, dict) else "") or "").lower()
        )
        anchors = catalogue_df[
            (catalogue_df["gender"] == "women")
            & product_types.isin(["lehenga", "saree", "anarkali"])
            & catalogue_df["store"].str.lower().isin(public_stores())
        ]
        seed_ids = anchors.sample(30, random_state=42)["article_id"].astype(str).tolist()
        jewellery_wins = 0
        accessory_fill_count = 0
        n_trials = len(seed_ids)

        for seed_id in seed_ids:
            look = compose_outfit(
                catalogue_df, retriever,
                seed_article_id=seed_id, occasion_slug="wedding_guest", gender="women",
                brand_gender_default="women",
            )
            accessory = next(
                (c for c in look.get("complements", []) if c.get("_slot") == "accessory"), None
            )
            if accessory is None:
                continue
            accessory_fill_count += 1
            # A "Bangle Box" / "Jewellery Box" is not jewellery (2026-11-30, PR #153): the 2 wins
            # this test used to count on the public index were both ishhaara "Red Orange Velvet
            # Embroidered Bangle Box" rows, which the non-garment filter now removes.
            # MED-1 (2026-12-17): count only the composer's narrow bridal definition (a hair
            # ornament or belt typed "jewellery" is not a win).
            if bridal_jewellery_family(accessory) is not None:
                jewellery_wins += 1

        print(f"\n=== bridal wedding_guest accessory slot: {n_trials} trials ===")
        print(f"accessory slot filled: {accessory_fill_count}/{n_trials}")
        print(f"jewellery wins: {jewellery_wins}/{accessory_fill_count}")

        assert accessory_fill_count > 0, "accessory slot was never filled across any trial"
        assert jewellery_wins > 0, (
            "jewellery must win the bridal accessory slot at least once across "
            f"{accessory_fill_count} filled trials — got 0 (the live-proven bug)"
        )
