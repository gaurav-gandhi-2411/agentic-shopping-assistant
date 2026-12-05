"""AMENDMENT 5 harness: three named arms, repeat samples, blind pairs vs OFF. Offline (mock LLM)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from evals.grounding import run as harness

REPO = Path(__file__).resolve().parents[1]
LIVE15 = REPO / "evals" / "fixtures" / "grounding_live15.json"
SWITCHES = ("GROUNDED_RENDERING", "GROUNDED_STREAM_MODE", "PRICE_STRIP")

_SPEC = importlib.util.spec_from_file_location(
    "grounding_blind_pairs", REPO / "scripts" / "grounding_blind_pairs.py"
)
assert _SPEC and _SPEC.loader
pairs = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pairs)


@pytest.fixture(autouse=True)
def _restore_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # setenv first: delenv of an UNSET key records nothing, so apply_arm's writes would leak
    for key in SWITCHES:
        monkeypatch.setenv(key, "placeholder")
        monkeypatch.delenv(key)


# ---------------------------------------------------------------- arms and --sample


def test_each_arm_sets_exactly_the_documented_switches() -> None:
    env: dict[str, str] = {"PRICE_STRIP": "1", "GROUNDED_STREAM_MODE": "token", "OTHER": "keep"}
    harness.apply_arm("off", env)
    assert env == {"GROUNDED_RENDERING": "0", "OTHER": "keep"}
    harness.apply_arm("on-fixed", env)
    assert env == {
        "GROUNDED_RENDERING": "1",
        "GROUNDED_STREAM_MODE": "sentence",
        "OTHER": "keep",
    }
    harness.apply_arm("off-strip", env)
    assert env == {"GROUNDED_RENDERING": "0", "PRICE_STRIP": "1", "OTHER": "keep"}


def test_parse_sample_keeps_the_stratified_form_and_adds_the_repeat_index() -> None:
    assert harness.parse_sample(None, None) == (None, 1)
    assert harness.parse_sample("10,10", None) == ("10,10", 1)
    assert harness.parse_sample("1", "off") == (None, 1)
    assert harness.parse_sample("2", "on-fixed") == (None, 2)
    assert harness.parse_sample(" 2 ", "off-strip") == (None, 2)


@pytest.mark.parametrize("arm", ["off", None])
def test_a_second_sample_of_the_comparator_is_refused(arm: str | None) -> None:
    with pytest.raises(SystemExit):
        harness.parse_sample("2", arm)


def _run(tmp_path: Path, arm: str, *extra: str, mode: str = "mixed") -> dict[str, Any]:
    out = tmp_path / f"out_{arm}_{'_'.join(extra) or 'x'}".replace(" ", "")
    rc = harness.main(
        [
            "--llm",
            "mock",
            "--agent",
            "stub",
            "--mock-mode",
            mode,
            "--path",
            "ws",
            "--prompts-file",
            str(LIVE15),
            "--arm",
            arm,
            "--out-dir",
            str(out),
            *extra,
        ]
    )
    assert rc == 0
    return json.loads(next(out.glob("grounding_eval_*.json")).read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("arm", "rendering", "strip", "stream"),
    [
        ("off", "off", "off", None),
        ("on-fixed", "on", "off", "sentence"),
        ("off-strip", "off", "on", None),
    ],
)
def test_offline_smoke_for_every_arm_on_the_15_live_prompts(
    tmp_path: Path, arm: str, rendering: str, strip: str, stream: str | None
) -> None:
    rep = _run(tmp_path, arm)
    assert rep["arm"] == arm and rep["sample_no"] == 1
    assert rep["grounded_rendering"] == rendering and rep["price_strip"] == strip
    assert rep["grounded_stream_mode"] == stream
    assert rep["n_prompts"] == 15 and rep["n_runs"] == 15 and rep["measurement_valid"] is True
    assert rep["mock_gate"]["ok"], rep["mock_gate"]


def test_off_strip_texts_carry_no_price_and_on_fixed_has_no_unbacked_claim(tmp_path: Path) -> None:
    strip = _run(tmp_path, "off-strip", mode="ungrounded")
    assert all("₹" not in r["text"] for r in strip["runs"]), [r["text"] for r in strip["runs"]]
    # AMENDMENT 6: delivery and stock claims are stripped too, so nothing is left for the checker
    assert strip["by_kind"] == {} and strip["total_violations"] == 0
    fixed = _run(tmp_path, "on-fixed", mode="ungrounded")
    assert fixed["total_violations"] == 0


def test_second_sample_is_recorded_and_named_in_the_file(tmp_path: Path) -> None:
    rep = _run(tmp_path, "on-fixed", "--sample", "2")
    assert (
        rep["sample_no"] == 2 and rep["n_prompts"] == 15
    )  # whole prompt set, not a stratified cut
    out = tmp_path / "out_on-fixed_--sample_2"
    assert next(out.glob("*_on-fixed_s2.json"))


def test_sample_2_for_off_exits_before_running(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        harness.main(
            [
                "--llm",
                "mock",
                "--agent",
                "stub",
                "--arm",
                "off",
                "--sample",
                "2",
                "--out-dir",
                str(tmp_path),
            ]
        )
    assert not list(tmp_path.glob("*.json"))


# ---------------------------------------------------------------- blind pairs


def _reports(tmp_path: Path) -> dict[str, dict[str, Any]]:
    return {
        "off": _run(tmp_path, "off", mode="ungrounded"),
        "on-fixed": _run(tmp_path, "on-fixed", mode="ungrounded"),
        "off-strip": _run(tmp_path, "off-strip", mode="ungrounded"),
    }


def test_blind_pairs_are_seeded_balanced_unlabelled_and_keyed_separately(tmp_path: Path) -> None:
    reps = _reports(tmp_path)
    s1, k1 = pairs.build_pairs(reps["off"], reps["on-fixed"], "on-fixed", 42)
    s2, k2 = pairs.build_pairs(reps["off"], reps["on-fixed"], "on-fixed", 42)
    assert (s1, k1) == (s2, k2)  # same inputs, same files
    assert s1, "mock ungrounded vs grounded rendering must differ somewhere"
    flat = json.dumps(s1)
    assert "on-fixed" not in flat and '"off"' not in flat  # no arm labels in the judge data
    orders = {(v["A"], v["B"]) for v in k1["pairs"].values()}
    assert orders <= {("off", "on-fixed"), ("on-fixed", "off")}
    s3, k3 = pairs.build_pairs(reps["off"], reps["on-fixed"], "on-fixed", 7)
    assert k3["pairs"] != k1["pairs"] or len(k1["pairs"]) < 3  # another seed, another coin flips
    assert len(k1["pairs"]) + len(k1["identical"]) == 15


def test_identical_texts_are_skipped_not_judged(tmp_path: Path) -> None:
    reps = _reports(tmp_path)
    samples, key = pairs.build_pairs(reps["off"], reps["off"], "same", 42)
    assert samples == [] and len(key["identical"]) == 15


def test_pairs_from_different_prompt_sets_are_refused(tmp_path: Path) -> None:
    reps = _reports(tmp_path)
    other = dict(reps["on-fixed"], prompt_set_hash="0" * 64)
    with pytest.raises(ValueError, match="same prompt set"):
        pairs.build_pairs(reps["off"], other, "x", 42)


def test_cli_writes_judge_files_and_refuses_a_key_dir_inside_the_repo(tmp_path: Path) -> None:
    reps = _reports(tmp_path)
    paths = {}
    for name, rep in reps.items():
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(rep), encoding="utf-8")
        paths[name] = p
    base = [
        "build",
        "--off",
        str(paths["off"]),
        "--cand",
        f"on-fixed={paths['on-fixed']}",
        "--cand",
        f"off-strip={paths['off-strip']}",
        "--out-dir",
        str(tmp_path / "judge"),
    ]
    assert pairs.main([*base, "--key-dir", str(tmp_path / "keys")]) == 0
    assert (tmp_path / "judge" / "blind_pairs_on-fixed.md").is_file()
    assert (tmp_path / "keys" / "blind_key_off-strip.json").is_file()
    assert not list(
        (tmp_path / "judge").glob("blind_key*")
    )  # the key never sits with the judge files
    assert pairs.main([*base, "--key-dir", str(REPO / "reports" / "keys_must_not_exist")]) == 2
    assert not (REPO / "reports" / "keys_must_not_exist").exists()


def test_tally_applies_the_pre_registered_rule() -> None:
    key = {
        "candidate": "off-strip",
        "identical": ["p07/ws"],
        "pairs": {
            "s01": {"A": "off", "B": "off-strip"},
            "s02": {"A": "off-strip", "B": "off"},
            "s03": {"A": "off", "B": "off-strip"},
            "s04": {"A": "off", "B": "off-strip"},
        },
    }
    # s01 A = off, s02 B = off, s03 A = off, s04 tie -> 0 wins + 1 tie < 3 off wins
    lost = pairs.tally(key, {"s01": "A", "s02": "B", "s03": "A", "s04": "tie"})
    assert (lost["candidate_wins"], lost["ties"], lost["off_wins"]) == (0, 1, 3)
    assert lost["qualifies_for_this_judge"] is False and lost["identical_not_judged"] == 1
    # 2 wins + 1 tie >= 1 off win -> qualifies (the rule is wins + ties >= off wins; equality passes)
    won = pairs.tally(key, {"s01": "B", "s02": "tie", "s03": "B", "s04": "A"})
    assert (won["candidate_wins"], won["ties"], won["off_wins"]) == (2, 1, 1)
    assert won["qualifies_for_this_judge"] is True
    with pytest.raises(ValueError):
        pairs.tally(key, {"s01": "B"})
    with pytest.raises(ValueError):
        pairs.tally(key, {"s01": "C", "s02": "A", "s03": "A", "s04": "A"})
