"""Fashion allowlist (and, before it, the non-garment filter) on the outfit path: compose_outfit (looks), more_options
(`anchor_alternates`) and the `_BiasedRetriever` / `_SearchMemo` wrappers all retrieve through
`HybridRetriever`, so a box must never reach them (docs/search-non-garment-filter.md).

Hermetic: stub dense/sparse retrievers over a 13-row in-memory catalogue, no index, no network.
"""
from __future__ import annotations

import pandas as pd
import pytest

from src.agents.outfit import composer
from src.catalogue.hygiene import NON_FASHION_FILTER_ENV
from src.retrieval.hybrid_search import HybridRetriever

# id, title, product_type, store. Boxes are ranked FIRST by the stubs: any leak is the top hit.
ROWS = [
    # Allowlist rows (docs/fashion-allowlist.md): nothing a denylist lists, all must stay out of
    # every outfit path: a hamper, a phone case and a row no step can place (unknown noun).
    ("x1", "Bridal Hamper Box A", "hampers", "mortantra"),
    ("x2", "Gold Flower Beaded Phone Case", "Fashion", "ishhaara"),
    ("x3", "Aristocrat Adorn", "Fashion", "ishhaara"),
    ("a1", "Brocade Lehenga Box", "lehenga", "ishhaara"),
    ("a2", "Trousseau Trunk Or Lehenga Box", "lehenga", "ishhaara"),
    ("a3", "Red Sangeet Lehenga Choli Set", "lehenga", "tjori"),
    ("a4", "Pink Mirror Work Bridal Lehenga", "lehenga", "5-elements"),
    ("b1", "Velvet Bangle Box", "Fashion", "ishhaara"),
    ("b2", "Mini Trunk Box With Pearl String", "Fashion", "ishhaara"),
    ("b3", "Gold Kundan Chandelier Earrings", "earrings", "voylla"),
    ("b4", "Pearl Choker Necklace", "necklace", "voylla"),
    ("b5", "Gold Kundan Bangles Set", "bangles", "sukkhi"),
    ("f1", "Gold Embellished Juttis", "jutti", "taurjuttis"),
    ("f2", "Block Heel Sandals Gold", "sandals", "campusshoes"),
    ("c1", "Embroidered Potli Bag", "bag", "tjori"),
    ("c2", "Gift Box Clutch Hamper Trunk Organiser", "bag", "ishhaara"),
]
BOXES = {"a1", "a2", "b1", "b2", "c2", "x1", "x2", "x3"}  # everything that must never surface


class _Dense:
    def __init__(self, ids: list[str]) -> None:
        self.article_ids = ids
        self._ids = ids

    def search(self, query: str, top_k: int, params: object = None) -> list[tuple[str, float]]:
        return [(a, 1.0) for a in self._ids]  # ignores the selector: the post-fetch guard holds


class _Sparse:
    def __init__(self, ids: list[str]) -> None:
        self._ids = ids

    def search(
        self, query: str, top_k: int, allowed_ids: object = None
    ) -> list[tuple[str, float]]:
        return [(a, 1.0) for a in self._ids]


def _build() -> tuple[HybridRetriever, pd.DataFrame]:
    order = [r[0] for r in ROWS]
    df = pd.DataFrame(
        {
            "article_id": order,
            "prod_name": [r[1] for r in ROWS],
            "display_name": [r[1] for r in ROWS],
            "product_type_name": [r[2] for r in ROWS],
            "store": [r[3] for r in ROWS],
            "gender": "women",
            "detail_desc": "festive wear",
            "colour_group_name": "Red",
            "price_inr": 1500.0,
            "image_url": "http://x/y.jpg",
            "pdp_handle": "h",
            "facets": [{"product_type_name": r[2]} for r in ROWS],
        }
    )
    cfg = {"retrieval": {"top_k": 10, "rrf_k": 60, "final_k": 10}}
    return HybridRetriever(_Dense(order), _Sparse(order), df.copy(), cfg), df


def _look_ids(res: dict) -> set[str]:
    out: set[str] = set()
    seed = res.get("seed_item")
    if isinstance(seed, dict):
        out.add(str(seed.get("article_id")))
    for c in res.get("complements") or []:
        if isinstance(c, dict):
            out.add(str(c.get("article_id")))
    return out


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INCLUDE_NON_PUBLIC_STORES", "1")
    monkeypatch.delenv(NON_FASHION_FILTER_ENV, raising=False)


@pytest.mark.parametrize("mode", ["alternate_colour", "formality_shift", "ethnic_shift", "x"])
def test_biased_retriever_and_search_memo_never_return_a_box(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    retriever, _ = _build()
    biased = composer._BiasedRetriever(retriever, mode, set(), "sangeet", "women")
    for q in ("lehenga", "jewellery earrings", "bag clutch", "footwear"):
        assert not {i["article_id"] for i in biased.search(q, top_k=10)} & BOXES, (mode, q)
        memo = composer._SearchMemo(biased)
        assert not {i["article_id"] for i in memo.search(q, top_k=10)} & BOXES, (mode, q)
    # control: with the kill switch off the same stub pool does return boxes, so the assertions
    # above are not vacuous
    monkeypatch.setenv(NON_FASHION_FILTER_ENV, "0")
    assert {i["article_id"] for i in biased.search("lehenga", top_k=10)} & BOXES


def test_compose_outfit_and_more_options_have_no_box() -> None:
    retriever, df = _build()
    res = composer.compose_outfit(
        df, retriever, occasion_slug="sangeet", gender="women", budget_inr=20000.0
    )
    look = _look_ids(res)
    more_options = {str(i.get("article_id")) for i in (res.get("anchor_alternates") or [])}
    assert look, "outfit came back empty: the test would prove nothing"
    assert not look & BOXES
    assert not more_options & BOXES
