"""Part B of the gender-mix change: a gender-free query gets at least two cards of each gender in
the top 5 when both genders have candidates above the relevance floor (rule 4b of
src/agents/search_postprocess.py), and nothing changes otherwise.

Hermetic: plain dicts for select_results; synthetic catalogue + mocked retrieval for search_node.
"""

from __future__ import annotations

import pytest

from src.agents import search_postprocess as pp
from tests.test_plain_search_postprocess_graph import _row, _run

_STORES = tuple(f"store{i}" for i in range(20))


def _card(i: int, gender: str, score: float, store: str | None = None) -> dict:
    t = f"{gender} kurta {i}"
    return {
        "article_id": f"a{i:02d}", "store": store or _STORES[i], "prod_name": t, "display_name": t,
        "price_inr": 1000.0 + i, "gender": gender, "colour": f"C{i}", "image_url": None,
        "product_type": "kurta", "score": score,
    }


def _ranked(spec: str, scores: list[float] | None = None) -> list[dict]:
    """'MMMMMMMMWW' -> cards in that order (M men, W women, U unisex), scores falling from 1.0."""
    names = {"M": "men", "W": "women", "U": "unisex"}
    return [
        _card(i, names[c], scores[i] if scores else 1.0 - 0.02 * i) for i, c in enumerate(spec)
    ]


def _genders(items: list[dict]) -> str:
    return "".join({"men": "M", "women": "W"}.get(i["gender"], "U") for i in items)


def _select(ranked: list[dict], **kw: object) -> tuple[list[dict], dict]:
    return pp.select_results(ranked, 5, interleave_genders=True, mix_window=8, **kw)  # type: ignore[arg-type]


class TestSelectResults:
    def test_men_only_window_is_topped_up_with_women_from_behind_it(self) -> None:
        ranked = _ranked("MMMMMMMMMMWWW")
        before, _ = _select(ranked)
        after, rep = _select(ranked, min_per_gender=2)
        assert _genders(before) == "MMMMM"
        assert _genders(after).count("W") == 2 and _genders(after).count("M") == 3
        assert _genders(after) == "MWMWM"  # the best-ranked gender first, then alternating
        assert rep["gender_mix_pulled"] == 2 and rep["interleaved"]

    def test_rank_order_is_kept_within_each_gender(self) -> None:
        ranked = _ranked("MMMMMMMMMMWWW")
        after, _ = _select(ranked, min_per_gender=2)
        men = [i["article_id"] for i in after if i["gender"] == "men"]
        women = [i["article_id"] for i in after if i["gender"] == "women"]
        assert men == ["a00", "a01", "a02"]
        assert women == ["a10", "a11"]  # the two best-ranked women, not a12

    def test_unisex_cards_ahead_of_the_pulled_cards_do_not_starve_the_other_gender(self) -> None:
        # Raw rank puts the pulled women behind every unisex card in the window; the alternation
        # used to wait on them while the unisex cards were taken, leaving one man and no turn.
        after, rep = _select(_ranked("MMUUUUUUWWW"), min_per_gender=2)
        assert _genders(after) == "MWMWU"
        assert rep["gender_mix_pulled"] == 2

    def test_a_gender_with_one_card_in_the_window_is_topped_up_to_two(self) -> None:
        ranked = _ranked("MMMMMMMWMMWWW")
        after, rep = _select(ranked, min_per_gender=2)
        assert _genders(after).count("W") == 2
        assert rep["gender_mix_pulled"] == 1  # a07 was already in the window

    def test_women_below_the_relevance_floor_are_not_pulled(self) -> None:
        scores = [1.0] * 10 + [0.19, 0.19, 0.19]  # floor = 0.20 x best = 0.20
        ranked = _ranked("MMMMMMMMMMWWW", scores)
        after, rep = _select(ranked, min_per_gender=2)
        assert _genders(after) == "MMMMM" and rep["gender_mix_pulled"] == 0
        assert [i["article_id"] for i in after] == [i["article_id"] for i in ranked[:5]]

    def test_only_the_cards_above_the_floor_are_pulled(self) -> None:
        scores = [1.0] * 10 + [0.5, 0.19, 0.19]
        after, rep = _select(_ranked("MMMMMMMMMMWWW", scores), min_per_gender=2)
        assert _genders(after).count("W") == 1 and rep["gender_mix_pulled"] == 1

    def test_no_card_of_the_other_gender_means_no_change(self) -> None:
        ranked = _ranked("MMMMMMMMMMMMM")  # a sherwani query: no women anywhere
        on, rep = _select(ranked, min_per_gender=2)
        off, _ = _select(ranked)
        assert [i["article_id"] for i in on] == [i["article_id"] for i in off]
        assert not rep["interleaved"]

    def test_unisex_cards_never_count_as_a_gender_or_get_pulled(self) -> None:
        ranked = _ranked("MMMMMMMMUUUUU")
        on, rep = _select(ranked, min_per_gender=2)
        off, _ = _select(ranked)
        assert [i["article_id"] for i in on] == [i["article_id"] for i in off]
        assert rep["gender_mix_pulled"] == 0

    def test_a_gendered_query_is_untouched(self) -> None:
        ranked = _ranked("MMMMMMMMMMWWW")
        out, rep = pp.select_results(
            ranked, 5, interleave_genders=False, mix_window=8, min_per_gender=2
        )
        assert _genders(out) == "MMMMM" and not rep["interleaved"]

    def test_default_is_off(self) -> None:
        ranked = _ranked("MMMMMMMMMMWWW")
        default, _ = _select(ranked)
        explicit_off, _ = _select(ranked, min_per_gender=0)
        assert [i["article_id"] for i in default] == [i["article_id"] for i in explicit_off]

    def test_a_pulled_card_the_store_cap_rejects_is_skipped_for_the_next_one(self) -> None:
        ranked = _ranked("MMMMMMMMMMWWW")
        for i in (1, 10, 11):  # store0 takes a00, a10, a01 and is then full: a11 is rejected
            ranked[i]["store"] = ranked[0]["store"]
        after, rep = _select(ranked, min_per_gender=2)
        assert [i["article_id"] for i in after if i["gender"] == "women"] == ["a10", "a12"]
        assert rep["removed"].get("store_cap", 0) >= 1

    def test_a_card_is_never_shown_twice(self) -> None:
        after, _ = _select(_ranked("MMMMMMMMMMWWWMM"), min_per_gender=2)
        ids = [i["article_id"] for i in after]
        assert len(ids) == len(set(ids)) == 5

    def test_missing_scores_apply_no_floor(self) -> None:
        ranked = _ranked("MMMMMMMMMMWWW")
        for it in ranked:
            del it["score"]
        after, _ = _select(ranked, min_per_gender=2)
        assert _genders(after).count("W") == 2


class TestKillSwitch:
    @pytest.mark.parametrize("value", ["0", "false", "OFF", "no"])
    def test_off_values(self, monkeypatch: pytest.MonkeyPatch, value: str) -> None:
        monkeypatch.setenv("GENDER_MIX", value)
        assert not pp.gender_mix_enabled()

    def test_default_on(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GENDER_MIX", raising=False)
        assert pp.gender_mix_enabled()


def _men_first_catalogue() -> list[dict]:
    men_stores = ("kalpraag", "kisah", "jadeblue", "rathore", "mohanlalsons", "powerlook", "jompers")
    women_stores = ("libas", "fashor", "tjori", "vastramay")  # real, public stores
    rows = [
        _row(i, men_stores[i % 7], "men", f"Yellow Printed Kurta Set {i}", 2000.0 + i)
        for i in range(10)
    ]
    rows += [
        _row(10 + j, women_stores[j], "women", f"Black Floral Straight Kurta Set {j}", 1300.0 + j)
        for j in range(4)
    ]
    return rows


class TestSearchNode:
    def test_gender_free_query_shows_at_least_two_of_each_gender(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("GENDER_MIX", raising=False)
        items = _run(_men_first_catalogue(), "kurta set")["retrieved_items"]
        genders = [i["gender"] for i in items]
        assert len(items) == 5 and genders.count("women") >= 2 and genders.count("men") >= 2

    def test_kill_switch_restores_the_men_only_list(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GENDER_MIX", "0")
        items = _run(_men_first_catalogue(), "kurta set")["retrieved_items"]
        assert {i["gender"] for i in items} == {"men"}

    def test_gendered_query_is_unchanged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GENDER_MIX", raising=False)
        items = _run(_men_first_catalogue(), "men's kurta set")["retrieved_items"]
        assert {i["gender"] for i in items} == {"men"}
