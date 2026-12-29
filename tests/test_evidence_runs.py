"""Evidence-only refresh runs: the spacing guard and how the workflow wires the evidence. Hermetic."""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "ops"))
import evidence_spacing as es  # noqa: E402

NOW = datetime(2026, 12, 30, 20, 0, tzinfo=timezone.utc)
WF = yaml.safe_load((ROOT / ".github/workflows" / es.WORKFLOW).read_text(encoding="utf-8"))
STEPS = WF["jobs"]["build"]["steps"]


def _run(i: int, started_h: float, ended_h: float, **kw: Any) -> dict[str, Any]:
    """A run that started / ended so many hours before NOW."""
    return {
        "databaseId": i,
        "displayTitle": es.TITLE,
        "status": "completed",
        "startedAt": (NOW - timedelta(hours=started_h)).isoformat().replace("+00:00", "Z"),
        "updatedAt": (NOW - timedelta(hours=ended_h)).isoformat().replace("+00:00", "Z"),
        **kw,
    }


def _refusal(*runs: dict[str, Any], fetch: str = "success") -> str:
    def read(*args: str) -> Any:
        if args[1] == "list":
            return [_run(1, 0, 0, status="in_progress"), *runs]
        name = next(s["name"] for s in STEPS if "delta_fetch.py" in s.get("run", ""))
        return {"jobs": [{"steps": [{"name": "x", "conclusion": "success"}, {"name": name, "conclusion": fetch}]}]}  # fmt: skip

    return es.refusal(1, NOW, read)


def test_the_first_run_of_the_day_may_start() -> None:
    assert _refusal() == ""
    assert _refusal(_run(2, 30, 29), _run(3, 40, 39)) == ""  # yesterday's
    assert _refusal(_run(2, 1, 0.5, displayTitle="Catalogue refresh")) == ""  # another kind of run


def test_eight_hours_from_the_end_of_the_last_one() -> None:
    assert _refusal(_run(2, 9, 8)) == ""
    assert "wait 8 hours" in _refusal(_run(2, 9, 7.99))


def test_at_most_two_a_day() -> None:
    assert "already started today" in _refusal(_run(2, 10, 9), _run(3, 19, 18.5))
    assert _refusal(_run(2, 10, 9), _run(3, 20.5, 20)) == ""  # the first one started yesterday


def test_a_run_that_never_contacted_a_store_does_not_count() -> None:
    assert _refusal(_run(2, 1, 0.9), fetch="skipped") == ""
    assert _refusal(_run(2, 1, 0.9), fetch="failure") != ""


def test_unfinished_or_unreadable_runs_refuse(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "not finished" in _refusal(_run(2, 1, 0, status="in_progress"))
    assert es.refusal(1, NOW, lambda *a: []) != ""

    def fail(*a: Any, **k: Any) -> None:
        raise subprocess.CalledProcessError(1, "gh")

    monkeypatch.setattr(es.subprocess, "run", fail)
    assert es.main(["--this-run", "1"]) == 1


def test_the_run_title_is_the_one_the_guard_looks_for() -> None:
    assert f"inputs.evidence_only && '{es.TITLE}' ||" in WF["run-name"]


def _index(part: str) -> int:
    (i,) = [i for i, s in enumerate(STEPS) if part in s.get("run", "")]
    return i


def test_the_guard_runs_before_any_store_is_contacted() -> None:
    assert _index("evidence_spacing.py") < _index("delta_fetch.py")
    assert STEPS[_index("evidence_spacing.py")]["if"] == "inputs.evidence_only == true"


def test_the_evidence_is_collected_between_the_fetch_and_the_build_and_kept() -> None:
    evidence, build = _index("drop_evidence.py"), _index("incremental_build.py")
    assert _index("delta_fetch.py") < evidence < build
    assert "continue-on-error" not in STEPS[evidence] and "if" not in STEPS[evidence]
    upload = STEPS[evidence + 1]
    assert upload["with"]["name"] == "catalogue-refresh-evidence" and "if" not in upload
    assert "drop-evidence.json" in upload["with"]["path"] and "__sitemap" in upload["with"]["path"]
    assert "--evidence drop-evidence.json" in STEPS[build]["run"]
    assert '--require-publishable --executes-drops"; fi' in STEPS[build]["run"]
    samples = [s["run"] for s in STEPS if "dead_link_sample.py check" in s.get("run", "")]
    assert len(samples) == 2 and all("--earlier dead_links_evidence.json" in s for s in samples)


def test_an_evidence_only_run_builds_and_publishes_nothing() -> None:
    allowed = ("delta_fetch.py", "drop_evidence.py", "evidence_spacing.py")
    for s in STEPS[_index("delta_fetch.py") :]:
        cond = s.get("if", "")
        runs = s.get("run", "")
        if any(a in runs for a in allowed) or "upload-artifact" in s.get("uses", ""):
            continue
        assert "evidence_only != true" in cond or "steps.build.outcome == 'success'" in cond, s
    assert "evidence_only != true" in WF["jobs"]["publish"]["if"]
    checks = next(s["run"] for s in STEPS if s.get("name") == "Validate inputs")
    part = checks.split('if [ "$EVIDENCE_ONLY" = "true" ]')[1]
    for need in ("refs/heads/master", '"$PUBLISH" != "true"', '-n "$STORES"', '-z "$PREV_RUN"'):
        assert need in part


def test_only_evidence_of_a_master_run_of_this_workflow_is_taken() -> None:
    run = next(s["run"] for s in STEPS if s.get("name") == "Evidence of an earlier run")
    assert f'"master|{WF["name"]}"' in run and "|| echo" not in run


def test_an_ordinary_run_does_not_reuse_the_listings_of_the_evidence() -> None:
    lines = STEPS[_index("delta_fetch.py")]["run"].splitlines()
    (at,) = [i for i, x in enumerate(lines) if "prev_evidence/raw" in x]
    assert 'if [ "$EVIDENCE_ONLY" = "true" ]' in lines[at - 2]
