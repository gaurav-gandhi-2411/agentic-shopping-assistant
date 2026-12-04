"""Stats and plumbing of scripts/judge_fashion_sample.py on toy data (no API, no catalogue)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import judge_fashion_sample as j  # noqa: E402


class TestWilson:
    def test_zero_of_two_hundred(self) -> None:
        lo, hi = j.wilson_interval(0, 200)
        assert lo == pytest.approx(0.0, abs=1e-12)
        assert hi == pytest.approx(3.841459 / 203.841459, abs=1e-6)  # z^2 / (n + z^2)

    def test_two_of_two_hundred(self) -> None:
        lo, hi = j.wilson_interval(2, 200)
        assert lo == pytest.approx(0.002760, abs=2e-4)
        assert hi == pytest.approx(0.035722, abs=2e-4)

    def test_edges(self) -> None:
        assert j.wilson_interval(0, 0) == (0.0, 1.0)
        lo, hi = j.wilson_interval(10, 10)
        assert hi == pytest.approx(1.0) and lo < 1.0


class TestConsensus:
    def test_majority_and_no_majority(self) -> None:
        assert j.consensus(["fashion", "fashion", "not_fashion"]) == "fashion"
        assert j.consensus(["fashion", "not_fashion", "unsure"]) == "none"
        assert j.consensus(["unsure", "unsure", "fashion"]) == "unsure"
        assert j.consensus([]) == "none"

    def test_two_judges_must_agree(self) -> None:
        assert j.consensus(["fashion", "fashion"]) == "fashion"
        assert j.consensus(["fashion", "not_fashion"]) == "none"

    def test_error_rules_per_sample_kind(self) -> None:
        # newly excluded rows: wrongly excluded = judged fashion (or undecidable)
        assert j.is_error("excluded", "fashion")
        assert j.is_error("excluded", "none")
        assert not j.is_error("excluded", "not_fashion")
        assert not j.is_error("excluded", "unsure")
        assert j.is_error("excluded", "unsure", count_unsure=True)
        # still-eligible rows: leaked = judged not fashion (or undecidable)
        assert j.is_error("eligible", "not_fashion")
        assert j.is_error("eligible", "none")
        assert not j.is_error("eligible", "fashion")
        with pytest.raises(ValueError, match="kind"):
            j.is_error("other", "fashion")


class TestAgreement:
    def test_cohen_kappa_known_value(self) -> None:
        a = ["fashion", "fashion", "not_fashion", "fashion"]
        b = ["fashion", "fashion", "not_fashion", "not_fashion"]
        assert j.cohen_kappa(a, b) == pytest.approx(0.5)

    def test_cohen_kappa_perfect_and_degenerate(self) -> None:
        x = ["fashion", "not_fashion", "fashion"]
        assert j.cohen_kappa(x, x) == pytest.approx(1.0)
        assert j.cohen_kappa(["fashion"] * 3, ["fashion"] * 3) == 1.0
        assert j.cohen_kappa(["fashion"] * 3, ["not_fashion"] * 3) == 0.0  # total disagreement
        with pytest.raises(ValueError, match="equal-length"):
            j.cohen_kappa(["fashion"], [])

    def test_krippendorff_known_value(self) -> None:
        units = [["a", "a"], ["a", "a"], ["b", "b"], ["a", "b"]]
        assert j.krippendorff_alpha_nominal(units) == pytest.approx(1 - 14 / 30)

    def test_krippendorff_perfect_and_no_variation(self) -> None:
        assert j.krippendorff_alpha_nominal([["a", "b", "a"], ["b", "b", "b"], ["a", "a", "a"]]) < 1.0
        assert j.krippendorff_alpha_nominal([["a", "a"], ["b", "b"]]) == pytest.approx(1.0)
        assert j.krippendorff_alpha_nominal([["a", "a"], ["a", "a"]]) == 1.0

    def test_krippendorff_handles_missing_values(self) -> None:
        # a unit with one rating carries no pairing information and is ignored
        assert j.krippendorff_alpha_nominal([["a", "a"], ["b", "b"], ["a"]]) == pytest.approx(1.0)


def _sample(n: int) -> list[dict]:
    return [{"id": str(i), "store": "s", "product_type": "t", "title": f"item {i}", "tags": ""} for i in range(n)]


class TestScore:
    def test_excluded_sample_counts_fashion_consensus_as_error(self) -> None:
        sample = _sample(10)
        # items 0 and 1: two of three judges say fashion -> wrongly excluded; item 2: split
        a = {str(i): "not_fashion" for i in range(10)} | {"0": "fashion", "1": "fashion", "2": "fashion"}
        b = {str(i): "not_fashion" for i in range(10)} | {"0": "fashion", "1": "fashion", "2": "unsure"}
        c = {str(i): "not_fashion" for i in range(10)} | {"0": "fashion", "2": "not_fashion"}
        res = j.score("excluded", sample, {"a": a, "b": b, "c": c})
        assert res["errors"] == 3  # items 0, 1 (consensus fashion) and 2 (no consensus)
        assert res["error_rate"] == pytest.approx(0.3)
        assert res["pass_point_estimate"] is False
        assert res["wilson95"]["upper"] > 0.3 > res["wilson95"]["lower"]
        assert res["per_judge_contradictions"] == {"a": 3, "b": 2, "c": 1}
        assert {r["id"] for r in res["error_rows"]} == {"0", "1", "2"}

    def test_eligible_sample_counts_not_fashion_consensus_as_error(self) -> None:
        sample = _sample(200)
        allf = {str(i): "fashion" for i in range(200)}
        leak = allf | {"5": "not_fashion", "6": "not_fashion"}
        res = j.score("eligible", sample, {"a": leak, "b": leak, "c": allf})
        assert res["errors"] == 2
        assert res["pass_point_estimate"] is True  # 2 / 200 = 1.0%
        assert res["wilson95"]["upper"] == pytest.approx(0.0357, abs=1e-3)

    def test_unsure_consensus_is_reported_separately(self) -> None:
        sample = _sample(4)
        u = {str(i): "fashion" for i in range(4)} | {"0": "unsure"}
        res = j.score("eligible", sample, {"a": u, "b": u, "c": u})
        assert res["errors"] == 0
        assert res["errors_unsure_counted"] == 1

    def test_missing_judgments_are_counted_and_make_no_consensus(self) -> None:
        sample = _sample(3)
        full = {"0": "fashion", "1": "fashion", "2": "fashion"}
        part = {"0": "fashion"}
        res = j.score("eligible", sample, {"a": full, "b": part})
        assert res["missing_judgments"] == {"a": 0, "b": 2}
        assert res["errors"] == 2  # items 1, 2 have a single vote: no consensus

    def test_answer_key_is_attached_to_error_rows(self) -> None:
        sample = _sample(2)
        key = {"0": {"id": "0", "fashion_class": "", "source": "none", "reason": "no noun"}}
        a = {"0": "fashion", "1": "not_fashion"}
        res = j.score("excluded", sample, {"a": a, "b": a, "c": a}, key)
        row = next(r for r in res["error_rows"] if r["id"] == "0")
        assert row["classifier"]["reason"] == "no noun"


class TestCensus:
    """Amendment 2: gate (a) judges every newly excluded row; the tables are per store / type."""

    def _census(self) -> list[dict]:
        rows = [("chappers", "Fashion")] * 4 + [("voylla", "Others")] * 2 + [("ishhaara", "Fashion")] * 4
        return [{"id": str(i), "store": s, "product_type": p, "title": f"t{i}"} for i, (s, p) in enumerate(rows)]

    def test_per_store_and_per_type_breakdown_of_wrongly_excluded(self) -> None:
        census = self._census()
        # items 0 and 1 (chappers) are real fashion wrongly excluded; the rest are correct exclusions
        votes = {str(i): ("fashion" if i < 2 else "not_fashion") for i in range(10)}
        res = j.score("excluded", census, {"a": votes, "b": votes, "c": votes})
        assert res["n"] == 10 and res["errors"] == 2
        assert res["per_store"]["chappers"] == {"n": 4, "errors": 2, "error_rate": 0.5}
        assert res["per_store"]["voylla"]["errors"] == 0
        assert res["per_product_type"]["Fashion"]["n"] == 8
        assert list(res["per_store"]) == ["chappers", "ishhaara", "voylla"]  # biggest first, then name
        assert res["pass_point_estimate"] is False  # 20% > 1% bar
        assert res["wilson95"]["upper"] > 0.2

    def test_a_clean_census_passes_with_a_nonzero_wilson_upper_bound(self) -> None:
        census = self._census()
        votes = {str(i): "not_fashion" for i in range(10)}
        res = j.score("excluded", census, {"a": votes, "b": votes, "c": votes})
        assert res["errors"] == 0 and res["pass_point_estimate"] is True
        assert 0 < res["wilson95"]["upper"] < 0.35

    def test_census_prompts_omit_the_tags_field(self) -> None:
        ((_ids, text),) = j.render_prompts(self._census()[:2])
        assert '"tags"' not in text and '"title"' in text


class TestIO:
    def test_load_judgments_tolerates_fences_arrays_and_aliases(self, tmp_path: Path) -> None:
        p = tmp_path / "a.txt"
        p.write_text(
            '```json\n{"id": "1", "label": "fashion"}\n{"id": "2", "label": "Not Fashion"}\n```\n'
            'noise {"id": "3", "label": "non-fashion"} {"id": "4", "label": "maybe"}\n'
            '[{"id": 5, "label": "unsure"}]',
            "utf-8",
        )
        assert j.load_judgments(p) == {"1": "fashion", "2": "not_fashion", "3": "not_fashion", "5": "unsure"}

    def test_prompts_are_blind_and_batched(self) -> None:
        sample = [
            {"id": str(i), "store": "s", "product_type": "t", "title": f"x{i}", "tags": "", "verdict": "LEAK"}
            for i in range(7)
        ]
        batches = j.render_prompts(sample, batch=3)
        assert [len(ids) for ids, _ in batches] == [3, 3, 1]
        for _ids, text in batches:
            assert "LEAK" not in text and '"verdict"' not in text  # only the 5 blind fields go out
            assert "not_fashion" in text

    def test_cli_round_trip(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        sample = tmp_path / "s.jsonl"
        sample.write_text("\n".join(json.dumps(s) for s in _sample(3)) + "\n", "utf-8")
        for name in "abc":
            (tmp_path / f"{name}.jsonl").write_text(
                "\n".join(json.dumps({"id": str(i), "label": "not_fashion"}) for i in range(3)), "utf-8"
            )
        out = tmp_path / "res.json"
        rc = j.main(
            ["score", "--kind", "excluded", "--sample", str(sample), "--out", str(out)]
            + [x for n in "abc" for x in ("--judge", f"{n}={tmp_path / (n + '.jsonl')}")]
        )
        assert rc == 0
        res = json.loads(out.read_text("utf-8"))
        assert res["errors"] == 0 and res["pass_point_estimate"] is True
        assert j.main(["prompts", "--sample", str(sample), "--out-dir", str(tmp_path / "p")]) == 0
        assert (tmp_path / "p" / "s_batch00.txt").exists()
        capsys.readouterr()
