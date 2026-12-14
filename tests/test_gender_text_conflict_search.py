"""Part A of the gender-mix change: plain search drops rows whose title states the opposite gender
of the query's gender, even when the catalogue's gender column says otherwise.

Hermetic: synthetic catalogue (titles copied from the real catalogue rows named in each test),
mocked dense/sparse retrieval, no index, no network.
"""

from __future__ import annotations

import json
import logging
import unittest.mock as mock

import pandas as pd
import pytest

from src.agents.tools import search_catalogue
from src.catalogue.cleaning import (
    gender_text_conflict_enabled,
    gender_text_conflict_mask,
    has_gender_text_conflict,
)
from src.retrieval.hybrid_search import HybridRetriever

_CONFIG: dict = {"retrieval": {"final_k": 10, "top_k": 10, "rrf_k": 60, "store_diversity": 0.0}}

# (article_id, store, product_type, catalogue gender label, real catalogue title)
_ROWS = [
    # labelled women, title says Men's / for Men / Mens mid-title (the 109 residual rows)
    ("j1", "jompers", "kurta", "women", "Embroidered Silk Blend Kurta Pyjama and Dupatta Set for Men"),
    ("v1", "vastramay", "dupatta", "women", "VASTRAMAY Men's Maroon Viscose Dupatta"),
    ("y1", "voylla", "Pendant", "women", "Eclipse Trishul Black Mens Pendant"),
    # ordinary rows both ways
    ("w1", "libas", "kurta", "women", "Pink Chikankari Kurta"),
    ("m1", "kisah", "kurta", "men", "Yellow Printed Kurta"),
    # labelled men, title says for Women mid-title (synthetic: the real residual rows are
    # "Girl's' ..." kids items the kids mask already removes, and a title that LEADS with Women's
    # is relabelled by the index-load gender fix, so neither exercises this path on its own)
    ("m2", "kisah", "kurta", "men", "Embroidered Straight Kurta for Women"),
    # genuinely dual-marketed: never a conflict in either direction
    ("d1", "kisah", "kurta", "women", "Cotton Kurta for Men Women"),
]


def _retriever() -> HybridRetriever:
    df = pd.DataFrame(
        [
            {
                "article_id": a, "store": s, "product_type_name": pt, "gender": g, "prod_name": t,
                "display_name": t, "detail_desc": "desc", "image_url": None, "price_inr": 900.0,
                "pdp_handle": None, "pdp_live": True,
                "facets": {"colour_group_name": "Black", "product_type_name": pt},
            }
            for a, s, pt, g, t in _ROWS
        ]
    )
    ids = df["article_id"].tolist()
    dense, sparse = mock.MagicMock(), mock.MagicMock()
    dense.search.return_value = [(a, 1.0 / (i + 1)) for i, a in enumerate(ids)]
    sparse.search.return_value = [(a, 1.0 / (i + 1)) for i, a in enumerate(ids)]
    return HybridRetriever(dense, sparse, df, _CONFIG)


def _ids(retriever: HybridRetriever, gender: str, **kw: object) -> set[str]:
    out = search_catalogue("kurta", {"gender": gender}, retriever, 10)["items"]
    return {i["article_id"] for i in out}


class TestMask:
    def test_mask_equals_row_by_row_rule(self) -> None:
        titles = [t for *_, t in _ROWS] + ["", "Garment Dyed Shirt", "Ladies Tote", "Boys Tee"]
        for gender in ("women", "men", "unisex"):
            expected = [has_gender_text_conflict(t, gender) for t in titles]
            got = gender_text_conflict_mask(pd.Series(titles), gender)
            assert got.tolist() == expected, gender

    def test_none_title_is_not_a_conflict(self) -> None:
        assert gender_text_conflict_mask(pd.Series([None, "Pink Kurta"]), "women").tolist() == [
            False,
            False,
        ]


class TestPlainSearch:
    def test_women_query_excludes_mens_titles_labelled_women(self) -> None:
        ids = _ids(_retriever(), "women")
        assert ids == {"w1", "d1"}  # j1, v1, y1 say Men's/for Men; m1/m2 are labelled men

    def test_men_query_drops_a_womens_title_labelled_men(self) -> None:
        # j1/v1/y1 are labelled women, so the label filter already keeps them out of a men query;
        # the rule's own men-side effect is dropping m2 ("... for Women" labelled men).
        ids = _ids(_retriever(), "men")
        assert ids == {"m1"}

    def test_rows_are_kept_when_the_rule_is_off(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GENDER_TEXT_CONFLICT", "0")
        assert _ids(_retriever(), "women") == {"j1", "v1", "y1", "w1", "d1"}
        assert _ids(_retriever(), "men") == {"m1", "m2"}

    def test_kill_switch_is_read_per_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        r = _retriever()
        assert "j1" not in _ids(r, "women")
        monkeypatch.setenv("GENDER_TEXT_CONFLICT", "0")
        assert "j1" in _ids(r, "women")
        monkeypatch.delenv("GENDER_TEXT_CONFLICT")
        assert "j1" not in _ids(r, "women")

    def test_no_gender_filter_means_no_exclusion(self) -> None:
        out = search_catalogue("kurta", None, _retriever(), 10)["items"]
        assert {i["article_id"] for i in out} >= {"j1", "v1", "y1", "m2"}

    def test_outfit_style_direct_search_is_unchanged(self) -> None:
        # the composer calls retriever.search directly (and has its own check): no flag, no change
        out = _retriever().search("kurta", top_k=10, filters={"gender": "women"})
        assert {i["article_id"] for i in out} >= {"j1", "v1", "y1"}

    def test_dual_marketed_title_is_kept_for_both_genders(self) -> None:
        assert not has_gender_text_conflict("Cotton Kurta for Men Women", "women")
        assert not has_gender_text_conflict("Cotton Kurta for Men Women", "men")

    def test_real_residual_titles_conflict_only_for_the_stated_gender(self) -> None:
        for title in (
            "VASTRAMAY Men's Maroon Viscose Dupatta",
            "Embroidered Silk Blend Kurta and Dupatta for Men",
            "Divine Krishna Thread Mens Rakhi For Brother | Voylla Rakhi",
        ):
            assert has_gender_text_conflict(title, "women")
            assert not has_gender_text_conflict(title, "men")
        assert has_gender_text_conflict("Girl's' Black Gown", "men")
        assert not has_gender_text_conflict("Girl's' Black Gown", "women")

    def test_event_logged_once_per_query_with_counts(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.INFO, logger="src.retrieval.hybrid_search"):
            search_catalogue("kurta", {"gender": "women"}, _retriever(), 10)
        events = [
            json.loads(r.message)
            for r in caplog.records
            if r.message.startswith('{"event": "gender_text_conflict_scan"')
        ]
        assert len(events) == 1
        assert events[0]["gender"] == "women"
        assert events[0]["excluded_count"] == 3  # j1, v1, y1
        assert events[0]["candidates"] == 2  # w1, d1

    def test_no_event_without_a_gender(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.INFO, logger="src.retrieval.hybrid_search"):
            search_catalogue("kurta", None, _retriever(), 10)
        assert not any("gender_text_conflict_scan" in r.message for r in caplog.records)


class TestKillSwitchParsing:
    @pytest.mark.parametrize("value", ["0", "false", "OFF", "no", " 0 "])
    def test_off_values(self, monkeypatch: pytest.MonkeyPatch, value: str) -> None:
        monkeypatch.setenv("GENDER_TEXT_CONFLICT", value)
        assert not gender_text_conflict_enabled()

    def test_default_on(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GENDER_TEXT_CONFLICT", raising=False)
        assert gender_text_conflict_enabled()
