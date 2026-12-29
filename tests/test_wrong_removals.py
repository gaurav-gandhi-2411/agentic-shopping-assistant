"""The content filters must not remove fashion products (master rehearsal 52312146949, 2026-12-28).

The rehearsal removed 24 held, in-stock products for what their title seemed to say: 18 as religious decor,
6 because title and type seemed to disagree. Titles and types below are the stores' own. The 9 correct decor
removals of the same run stay removed.
"""

from __future__ import annotations

import pytest

from src.catalogue.cleaning import is_religious_decor_item
from src.catalogue.hygiene import derive_category
from src.catalogue.normalizer import normalize_garment_type

NOT_DECOR = [
    "Fabric Clutches In D Shape Frame",
    "Designer Brooch Half Frame Clutch",
    "Designer Half Frame Beaded Clutch",
    "Designer Half Frame Clutch In Katdana And Sequence Work",
    "Square Gold Frame Earring",
    "Multicoloured Half Frame Clutch",
    "Designer Fabric Clutch In Apple Frame",
    "Designer Half Frame Clutch",
    "Designer Heavy Half Frame Clutch",
    "Pearl Embedded Designer Half Frame Clutch",
    "Designer Half Frame Clutch Bag",
    "Designer Crystal Half Frame Clutch",
    "Antique Kemp Stone And Lakshmi Idol Studded Mathapatti",
    "Designer D Shape Frame Embroidered Clutch",
    "Crescent Frame Faux Leather Cloud Bag",
    "Handpainted Traditional Idol Choker Necklace",
    "Vibrant Cherry Jutti with Silver Frame Detailing",
    "Leafy Affair Verdique Frame Stud Earrings",
]
DECOR = [
    "Radiant Elegance of Lord Krishna Idol",
    "Gift of Grace Lord Ganesha Idol",
    "Divine Decor Lord Ganesha Idol",
    "Gift of Abundance Lord Lakshmi Festive Idol",
    "Graceful Festive Lord Ganesha Idol",
    "Sacred Elegance Lord Ganesha Festive Idol",
    "Touch of Festive Lord Ganesha Idol",
    "Divine Gift of Love Lord Radha Krishna Idol",
    "Gift of Innocence Baby Krishna Idol",
]
# title, the store's product type, category it must get
HELD_BACK = [
    ("Malachite Tops", "Earrings", "jewellery"),
    ("South Indian Laxmi Jhumkas – Gold-Plated Ruby Floral Top R-2733", "Earrings", "jewellery"),
    ("Elna|100% Cotton Blue & White Pin Striped Shirt", "Shirt", "garment"),
    ("Emila|100% Cotton Blue & White Pin Striped Shirt", "Shirt", "garment"),
    ("Hinako|Linen Pin Tuck Relaxed Top", "Top", "garment"),
    ("Fiora|100% Viscose Relaxed Fit Pin Tuck Top", "Top", "garment"),
]


def test_all_24_are_here() -> None:
    assert (len(set(NOT_DECOR)), len({t for t, _, _ in HELD_BACK}), len(set(DECOR))) == (18, 6, 9)


OTHERS = [
    "Royal Lakshmi Idol Temple Jhumka",
    "Radha Krishna Idol Necklace",
    "Half Frame Clutch For Women",
    "Designer Clutch For Women With Half Frame",
    "Temple Necklace Set For Women With Lakshmi Idol",
]


@pytest.mark.parametrize("title", [*NOT_DECOR, *OTHERS])
def test_a_fashion_product_that_mentions_a_frame_or_an_idol_stays(title: str) -> None:
    assert not is_religious_decor_item(title)


@pytest.mark.parametrize(
    "title",
    [
        *DECOR,
        "Lakshmi Idol With Pearl Necklace",  # what is sold is the idol
        "Photo Frame for Earrings",
        "Ganesha Idol Gift Hamper",
        "Necklace Display Statue",
        "Kum Kum Box",
        # sold for an idol, or to dress one
        "Necklace For Ganesha Idol",
        "Mukut Mala For Durga Idol",
        "Dress For Krishna Statue",
        "Laddu Gopal Idol Dress",
        "Laddu Gopal Idol Lehenga",
        "Mata Rani Idol Dupatta",
        "Lakshmi Idol Shawl",
        # never a motif of something worn
        "Silver Photo Frame Pendant",
        "Wooden Photo-Frame Wall Watch",
        "Couple Photo Frames Keychain",
        "Kum Kum Box Necklace Set",
    ],
)
def test_decor_is_removed(title: str) -> None:
    assert is_religious_decor_item(title)


@pytest.mark.parametrize(("title", "store_type", "category"), HELD_BACK)
def test_title_and_type_do_not_contradict_each_other(
    title: str, store_type: str, category: str
) -> None:
    kind = normalize_garment_type(title, store_type).garment_type
    got = derive_category(kind, title)
    assert (got.category, got.quarantine_reason) == (category, "")


@pytest.mark.parametrize(
    ("title", "store_type"),
    [("Brooch Pin", "Accessories"), ("Kundan Saree Pin", "Fashion"), ("Pins For Saree", "Fashion")],
)
def test_a_pin_is_still_jewellery(title: str, store_type: str) -> None:
    assert normalize_garment_type(title, store_type).garment_type == "jewellery"


@pytest.mark.parametrize(
    ("title", "store_type"),
    [
        ("Black Formal Shirt", "earrings"),
        ("Cotton Shirt Top", "earrings"),
        ("Blue Kurta", "earrings"),
        ("Red Top", "necklace"),
    ],
)
def test_a_real_contradiction_is_still_held_back(title: str, store_type: str) -> None:
    assert derive_category(store_type, title).quarantine_reason
