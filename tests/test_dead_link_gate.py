"""The n=200 launch gate in scripts/ops/dead_link_sample.py (docs/ops/first-gated-rollout.md, 3).

Fakes only: no network, every clock is fake, the state files live in tmp_path.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import dead_link_sample as dl  # noqa: E402
import refresh_feed as rf  # noqa: E402

from src.config.store_registry import public_stores, refreshable_stores  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STORES = sorted(public_stores() & refreshable_stores())
ROWS_PER_STORE = 12


def _throttle() -> rf.DomainThrottle:
    clock = [0.0]

    def sleep(s: float) -> None:
        clock[0] += s

    return rf.DomainThrottle(clock=lambda: clock[0], sleep=sleep)


def _state(path: Path, per_store: dict[str, int] | None = None) -> Path:
    import numpy as np

    from src.refresh import state as st

    z = lambda d: np.zeros(d, np.float32)  # noqa: E731 - vectors are irrelevant here
    counts = per_store or dict.fromkeys(STORES, ROWS_PER_STORE)
    rows = [
        st.StateRow(
            s, f"{s}-{i}", "h", {"article_id": f"{s}-{i}", "pdp_handle": f"h{i}"},
            z(st.TEXT_DIM), z(st.CLIP_DIM),
        )
        for s, n in counts.items()
        for i in range(n)
    ]
    st.write_state(st.IndexState(rows, {}, "t", {}), path)
    return path


def _report(statuses: list[str]) -> dict[str, Any]:
    """A check()-shaped report: one store per row so per_store/strata are well formed."""
    rows = [
        {"store": "a", "article_id": str(i), "url": f"https://a.example/products/p{i}", "status": s}
        for i, s in enumerate(statuses)
    ]
    per: dict[str, dict[str, int]] = {"a": dict(Counter(statuses))}
    return {"rows": rows, "per_store": per}


# --- stratification -------------------------------------------------------------------------


def test_allocate_is_even_gives_back_unused_share_and_ignores_seed() -> None:
    cap = dict.fromkeys("abcd", 100)
    assert dl.allocate(cap, 10) == {"a": 3, "b": 3, "c": 2, "d": 2}  # remainder to the first stores
    assert dl.allocate({"a": 2, "b": 100, "c": 100}, 10) == {"a": 2, "b": 4, "c": 4}
    assert dl.allocate({"a": 1, "b": 1}, 10) == {"a": 1, "b": 1}  # fewer rows than n
    assert dl.allocate({}, 10) == {}


def test_gate_sample_is_about_five_per_store_and_deterministic(tmp_path: Path) -> None:
    state = _state(tmp_path / "s.npz")
    first = dl.make_gate_sample(state, 200, 42)
    assert first == dl.make_gate_sample(state, 200, 42)
    assert len(first) == 200
    per = Counter(r["store"] for r in first)
    assert set(per) == set(STORES) and len(STORES) == 38
    assert set(per.values()) == {5, 6} and sum(1 for v in per.values() if v == 6) == 200 - 5 * 38
    assert len({r["article_id"] for r in first}) == 200
    assert all(r["url"].startswith("https://") and "/products/h" in r["url"] for r in first)


def test_a_different_seed_changes_the_links_but_not_the_strata(tmp_path: Path) -> None:
    state = _state(tmp_path / "s.npz")
    a = dl.make_gate_sample(state, 200, 42)
    b = dl.make_gate_sample(state, 200, 43)
    assert {r["article_id"] for r in a} != {r["article_id"] for r in b}
    assert Counter(r["store"] for r in a) == Counter(r["store"] for r in b)


def test_gate_sample_interleaves_stores_and_redistributes_a_short_store(tmp_path: Path) -> None:
    counts = dict.fromkeys(STORES[:4], 50) | {STORES[0]: 2}
    state = _state(tmp_path / "s.npz", counts)
    out = dl.make_gate_sample(state, 20, 7)
    per = Counter(r["store"] for r in out)
    assert per[STORES[0]] == 2 and sum(per.values()) == 20
    assert out[0]["store"] != out[1]["store"]  # round robin, not store by store


# --- classification -------------------------------------------------------------------------


def test_evaluate_separates_dead_unverifiable_and_other() -> None:
    statuses = ["200", "404", "410", "403", "500", *sorted(dl.UNVERIFIABLE)]
    out = dl.evaluate(_report(statuses), seed=1)
    assert [r["status"] for r in out["dead"]] == ["404", "410"]
    assert sorted(r["reason"] for r in out["unverifiable"]) == sorted(
        [*dl.UNVERIFIABLE, "other_status:403", "other_status:500"]
    )
    assert out["scored"] == len(statuses) - len(dl.UNVERIFIABLE) - 2  # 403 and 500 left the base


@pytest.mark.parametrize("code", ["403", "500", "503", "451"])
def test_an_uninterpretable_status_is_unverifiable_never_live(code: str) -> None:
    out = dl.evaluate(_report(["404", code, *["200"] * 8]), seed=1)  # n=10
    assert [r["reason"] for r in out["unverifiable"]] == [f"other_status:{code}"]
    assert [r["status"] for r in out["dead"]] == ["404"]
    assert out["scored"] == 9 and out["standard_rate"] == pytest.approx(1 / 9)  # out of the base
    assert out["strict_rate"] == pytest.approx(2 / 10)  # and in the strict rate


def test_enough_5xx_rows_make_the_gate_inconclusive() -> None:
    assert dl.evaluate(_report(["503"] * 21 + ["200"] * 179), 1)["verdict"] == dl.INCONCLUSIVE
    assert dl.evaluate(_report(["503"] * 20 + ["200"] * 180), 1)["verdict"] == dl.PASS


def test_check_produces_every_unverifiable_reason() -> None:
    """Each reason the spec names comes out of check() itself, and evaluate() lists it."""
    sample = [
        {"store": s, "article_id": s, "url": f"https://{s}.example/products/p"}
        for s in ("redir", "robots", "unread", "net", "limited")
    ] + [{"store": "limited", "article_id": "l2", "url": "https://limited.example/products/q"}]

    def get(url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        host = url.split("/")[2]
        if url.endswith("/robots.txt"):
            return {
                "robots.example": rf.HttpResponse(200, {}, "User-agent: *\nDisallow: /products/\n"),
                "unread.example": rf.HttpResponse(503, {}, ""),
            }.get(host, rf.HttpResponse(404, {}, ""))
        if host == "redir.example":
            return rf.HttpResponse(301, {"location": "https://evil.example/x"}, "")
        if host == "net.example":
            raise rf.NetworkError("boom")
        if host == "limited.example":
            return rf.HttpResponse(429, {}, "")
        return rf.HttpResponse(200, {}, "ok")

    out = dl.evaluate(dl.check(sample, get, _throttle()), seed=1)
    reasons = sorted(r["reason"] for r in out["unverifiable"])
    assert reasons == sorted(
        ["redirect_refused", "robots_disallow", "robots_unreadable", "network_error", "429",
         "skipped_after_429"]
    )
    assert out["dead"] == [] and out["verdict"] == dl.INCONCLUSIVE


def test_check_limit_lets_the_gate_go_past_the_per_run_smoke_cap() -> None:
    sample = [
        {"store": "a", "article_id": str(i), "url": f"https://a.example/products/p{i}"}
        for i in range(dl.MAX_URLS + 5)
    ]

    def get(url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        return rf.HttpResponse(404 if url.endswith("/robots.txt") else 200, {}, "")

    assert dl.check(sample, get, _throttle())["n"] == dl.MAX_URLS  # the n=40 smoke is unchanged
    assert dl.check(sample, get, _throttle(), limit=len(sample))["n"] == dl.MAX_URLS + 5


# --- math -----------------------------------------------------------------------------------


def test_wilson_upper_matches_hand_computed_values() -> None:
    # Hand computation, z = 1.959964: 0/200 -> z^2/(n+z^2) = 3.841459/203.841459
    assert dl.wilson_upper(0, 200) == pytest.approx(0.018845, abs=1e-5)
    assert dl.wilson_upper(3, 200) == pytest.approx(0.043165, abs=1e-5)  # centre .024139 + .019026
    assert dl.wilson_upper(1, 100) == pytest.approx(0.054486, abs=1e-5)
    assert dl.wilson_upper(5, 0) == 1.0


def test_standard_and_strict_rates() -> None:
    statuses = ["404"] * 2 + ["network_error"] * 10 + ["200"] * 88  # n=100
    out = dl.evaluate(_report(statuses), seed=1)
    assert out["standard_rate"] == pytest.approx(2 / 90)  # unverifiable leave the denominator
    assert out["strict_rate"] == pytest.approx(12 / 100)
    assert out["wilson_upper_standard"] == pytest.approx(dl.wilson_upper(2, 90))
    assert out["wilson_upper_strict"] == pytest.approx(dl.wilson_upper(12, 100))
    assert dl.evaluate(_report(["network_error"] * 3), 1)["standard_rate"] is None


def test_the_bar_is_strictly_below_two_and_five_percent() -> None:
    assert dl.verdict(3, 0, 200) == dl.PASS  # 1.5 %, upper 4.3 %
    assert dl.verdict(4, 0, 200) == dl.FAIL  # exactly 2 % fails: the bar is strictly below
    assert dl.verdict(1, 0, 100) == dl.FAIL  # point 1 % but Wilson upper 5.4 %
    assert dl.verdict(0, 0, 200) == dl.PASS
    # upper exactly 5 % fails, just under passes
    assert not dl.meets_bar(0, 200, 0.05)
    assert dl.meets_bar(0, 200, 0.0499999)
    # point exactly 2 % fails even with a tiny upper bound
    assert not dl.meets_bar(2, 100, 0.01)
    assert dl.meets_bar(1, 100, 0.01)


def test_inconclusive_above_ten_percent_unverifiable_only() -> None:
    assert dl.verdict(0, 20, 200) == dl.PASS  # 20/200 = 10 % is not "more than 10 %"
    assert dl.verdict(0, 21, 200) == dl.INCONCLUSIVE
    assert dl.verdict(4, 20, 200) == dl.FAIL  # 4/180 = 2.2 % on the reduced base
    assert dl.verdict(0, 0, 0) == dl.INCONCLUSIVE  # an empty sample proves nothing


# --- resample and exit codes ----------------------------------------------------------------


def _flaky_get(unverifiable_first: int, dead: int = 0) -> Any:
    """First ``unverifiable_first`` product requests fail on the network; then ``dead`` 404s."""
    state = {"products": 0}

    def get(url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return rf.HttpResponse(404, {}, "")
        state["products"] += 1
        if state["products"] <= unverifiable_first:
            raise rf.NetworkError("down")
        if dead and state["products"] > unverifiable_first and (state["products"] % 50 == 0):
            return rf.HttpResponse(404, {}, "")
        return rf.HttpResponse(200, {}, "ok")

    return get


def test_21_unverifiable_resamples_with_a_new_seed_20_does_not(tmp_path: Path) -> None:
    state = _state(tmp_path / "s.npz")
    twenty = dl.run_gate(state, 42, 200, http_get=_flaky_get(20), throttle=_throttle())
    assert twenty["seeds"] == [42] and not twenty["resampled"]
    assert twenty["verdict"] == dl.PASS

    out = dl.run_gate(state, 42, 200, http_get=_flaky_get(21), throttle=_throttle())
    assert out["seeds"] == [42, 43] and out["resampled"] and out["same_strata"]
    assert [a["verdict"] for a in out["attempts"]] == [dl.INCONCLUSIVE, dl.PASS]
    assert out["verdict"] == dl.PASS  # the final verdict is the resample's
    assert out["attempts"][0]["strata"] == out["attempts"][1]["strata"]
    assert {r["article_id"] for r in dl.make_gate_sample(state, 200, 42)} != {
        r["article_id"] for r in dl.make_gate_sample(state, 200, 43)
    }


def test_a_second_inconclusive_stays_inconclusive_and_seeds_are_explicit(tmp_path: Path) -> None:
    state = _state(tmp_path / "s.npz")
    out = dl.run_gate(state, 5, 200, 99, http_get=_flaky_get(10_000), throttle=_throttle())
    assert out["seeds"] == [5, 99] and out["verdict"] == dl.INCONCLUSIVE
    with pytest.raises(ValueError, match="must differ"):
        dl.run_gate(state, 5, 200, 5, http_get=_flaky_get(0), throttle=_throttle())


def test_resample_makes_no_request_to_a_domain_that_answered_429(tmp_path: Path) -> None:
    """A 429 stops the domain for the whole gate run, resample included (verifier MED-1)."""
    state = _state(tmp_path / "s.npz")
    limited = {dl.STORE_REGISTRY[s].domain for s in STORES[:5]}
    calls: list[str] = []

    def get(url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        calls.append(url)
        host = url.split("/")[2]
        if url.endswith("/robots.txt"):
            return rf.HttpResponse(404, {}, "")
        return rf.HttpResponse(429 if host in limited else 200, {}, "")

    out = dl.run_gate(state, 42, 200, http_get=get, throttle=_throttle())
    assert out["seeds"] == [42, 43] and out["resampled"]
    assert [a["verdict"] for a in out["attempts"]] == [dl.INCONCLUSIVE, dl.INCONCLUSIVE]
    for dom in limited:  # robots.txt once + the one 429 page, nothing in attempt 2
        assert len([u for u in calls if u.split("/")[2] == dom]) == 2, dom
    second = out["attempts"][1]["unverifiable"]
    assert {r["reason"] for r in second if r["url"].split("/")[2] in limited} == {
        "skipped_after_429"
    }


def test_a_robots_429_stops_the_bare_host_and_its_www_alias() -> None:
    """verifier LOW-1: both site_key variants stop together."""
    sample = [
        {"store": "a", "article_id": "1", "url": "https://a.example/products/x"},
        {"store": "a", "article_id": "2", "url": "https://www.a.example/products/y"},
    ]
    calls: list[str] = []

    def get(url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        calls.append(url)
        return rf.HttpResponse(429, {}, "")

    out = dl.check(sample, get, _throttle())
    assert out["per_store"]["a"] == {"skipped_after_429": 2}
    assert calls == ["https://a.example/robots.txt"]  # nothing sent to www.a.example


def test_slow_store_list_is_shared_with_delta_fetch_without_importing_it() -> None:
    import delta_fetch

    assert delta_fetch.SLOW_STORES is rf.SLOW_STORES
    assert delta_fetch.SLOW_STORE_GAP_S == rf.SLOW_STORE_GAP_S == 3.0
    assert "import delta_fetch" not in Path(dl.__file__).read_text(encoding="utf-8")
    assert len(dl.slow_store_gaps()) == 13


def _run_cli(tmp_path: Path, get: Any, *extra: str) -> tuple[int, dict[str, Any]]:
    state = _state(tmp_path / "s.npz")
    out_json, out_md = tmp_path / "r.json", tmp_path / "r.md"
    rc = dl.main(
        ["gate", "--state", str(state), "--seed", "42", "--build-id", "b1",
         "--out-json", str(out_json), "--out-md", str(out_md), *extra],
        get=get,
        throttle=_throttle(),
    )
    return rc, json.loads(out_json.read_text(encoding="utf-8"))


def test_cli_exit_codes_pass_fail_inconclusive(tmp_path: Path) -> None:
    (tmp_path / "p").mkdir()
    rc, res = _run_cli(tmp_path / "p", _flaky_get(0))
    assert rc == 0 and res["verdict"] == dl.PASS and res["build_id"] == "b1"
    assert "Launch gate" in (tmp_path / "p" / "r.md").read_text(encoding="utf-8")
    (tmp_path / "f").mkdir()
    rc, res = _run_cli(tmp_path / "f", _flaky_get(0, dead=1))  # 4 x 404 of 200 = 2 %
    assert rc == 1 and res["verdict"] == dl.FAIL and len(res["attempts"][0]["dead"]) == 4
    (tmp_path / "i").mkdir()
    rc, res = _run_cli(tmp_path / "i", _flaky_get(10_000))
    assert rc == 2 and res["verdict"] == dl.INCONCLUSIVE and res["resampled"]


def test_cli_reports_a_broken_state_as_exit_3_not_a_fail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "missing.npz"
    rc = dl.main(
        ["gate", "--state", str(bad), "--out-json", str(tmp_path / "r.json"),
         "--out-md", str(tmp_path / "r.md")],
        throttle=_throttle(),
    )
    assert rc == dl.EXIT_ERROR == 3
    assert "gate error" in capsys.readouterr().err


def test_markdown_lists_dead_and_unverifiable_with_reasons() -> None:
    rep = _report(["404", "network_error", "200"])
    attempt = dl.evaluate(rep, 9)
    res = {"n_requested": 3, "seeds": [9], "resampled": False, "same_strata": True,
           "attempts": [attempt], "verdict": attempt["verdict"]}
    md = dl.gate_markdown(res, "build-x")
    assert "build-x" in md and "Seeds: [9]" in md
    assert "- 404 https://a.example/products/p0" in md
    assert "- network_error https://a.example/products/p1" in md
    assert "standard rate" in md and "strict rate" in md and "Wilson" in md


# --- workflow ------------------------------------------------------------------------------


def test_workflow_is_dispatch_only_least_privilege_and_never_cancels() -> None:
    wf = yaml.safe_load((ROOT / ".github/workflows/dead-link-gate.yml").read_text(encoding="utf-8"))
    triggers = wf.get("on", wf.get(True))  # YAML 1.1 reads a bare `on` as True
    assert list(triggers) == ["workflow_dispatch"]
    assert set(triggers["workflow_dispatch"]["inputs"]) == {
        "run_id", "seed", "resample_seed", "n", "allow_non_standard_n"
    }
    assert triggers["workflow_dispatch"]["inputs"]["n"]["default"] == "200"
    assert wf["permissions"] == {}
    assert wf["concurrency"]["cancel-in-progress"] is False
    job = wf["jobs"]["gate"]
    assert job["permissions"] == {"contents": "read", "actions": "read"}
    steps = json.dumps(job["steps"])  # code only: the header comments mention gcloud on purpose
    assert "gcloud" not in steps and "google-github-actions" not in steps
    assert "id-token" not in json.dumps(wf)


def _gate_workflow() -> dict[str, Any]:
    path = ROOT / ".github/workflows/dead-link-gate.yml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def test_no_step_script_interpolates_inputs_or_event_data() -> None:
    """Inputs reach the shell only through env, never spliced into a run: script (injection)."""
    for step in _gate_workflow()["jobs"]["gate"]["steps"]:
        run = step.get("run", "")
        assert "inputs." not in run and "github.event." not in run, step.get("name")
        assert "${{" not in run, step.get("name")


def test_gh_token_is_scoped_to_the_download_step_and_the_rollout_is_checked() -> None:
    job = _gate_workflow()["jobs"]["gate"]
    assert "GH_TOKEN" not in job["env"]
    holders = [s["name"] for s in job["steps"] if "GH_TOKEN" in s.get("env", {})]
    assert holders == ["Download the rolled-out build's state"]
    run = next(s for s in job["steps"] if s.get("name") == holders[0])["run"]
    assert "--json jobs" in run and '"rollout"' in run and "exit 3" in run
    assert "[!A-Za-z0-9._-]" in run  # BUILD_ID is validated before it reaches GITHUB_ENV
    assert run.index("[!A-Za-z0-9._-]") < run.index('BUILD_ID=$BUILD_ID" >> "$GITHUB_ENV"')
    assert "exit 1" not in run  # every refusal there is exit 3, never a verdict code


def test_non_standard_n_is_refused_without_the_flag_and_labelled_with_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    state = _state(tmp_path / "s.npz")
    base = ["gate", "--state", str(state), "--n", "100", "--out-json", str(tmp_path / "r.json"),
            "--out-md", str(tmp_path / "r.md")]
    assert dl.main(base, get=_flaky_get(0), throttle=_throttle()) == dl.EXIT_ERROR
    assert "not the pre-registered 200" in capsys.readouterr().err
    assert not (tmp_path / "r.json").exists()  # nothing was fetched or written
    rc = dl.main([*base, "--non-standard-n", "--rollout-check", "rollout ok"],
                 get=_flaky_get(0), throttle=_throttle())
    res = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    md = (tmp_path / "r.md").read_text(encoding="utf-8")
    assert rc == 0 and res["non_standard_n"] is True and "NON-STANDARD n" in res["label"]
    assert md.startswith("# NON-STANDARD n") and "not the launch gate" in md
    assert res["rollout_check"] == "rollout ok" and "Rollout check: rollout ok" in md
    # the standard n carries no label
    (tmp_path / "std").mkdir()
    _, std = _run_cli(tmp_path / "std", _flaky_get(0))
    assert std["non_standard_n"] is False and "label" not in std
