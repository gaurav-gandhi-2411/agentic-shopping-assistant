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
import evidence_source as ev  # noqa: E402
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


def _refusal(*runs: dict[str, Any], fetch: str = "success", attempt: int = 1) -> str:
    def read(*args: str) -> Any:
        if args[1] == "list":
            return [_run(1, 0, 0, status="in_progress"), *runs]
        name = next(s["name"] for s in STEPS if "delta_fetch.py" in s.get("run", ""))
        assert "jobs,attempt" in args
        return {"attempt": attempt, "jobs": [{"steps": [{"name": "x", "conclusion": "success"}, {"name": name, "conclusion": fetch}]}]}  # fmt: skip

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


def test_a_run_that_was_started_again_counts() -> None:
    """gh shows only its last attempt: a refused second one must not hide what the first one sent."""
    assert "wait 8 hours" in _refusal(_run(2, 1, 0.9), fetch="skipped", attempt=2)


def test_unfinished_or_unreadable_runs_refuse(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "not finished" in _refusal(_run(2, 1, 0, status="in_progress"))
    assert es.refusal(1, NOW, lambda *a: []) != ""

    def fail(*a: Any, **k: Any) -> None:
        raise subprocess.CalledProcessError(1, "gh")

    monkeypatch.setattr(es.subprocess, "run", fail)
    assert es.main(["--this-run", "1"]) == 1


def test_no_run_is_started_again() -> None:
    """A second attempt has a new request cap, and its evidence would look older than that of later runs."""
    first = next(s for s in STEPS if "run" in s)
    line = first["run"].splitlines()[0]
    assert line.startswith('[ "$GITHUB_RUN_ATTEMPT" = "1" ] ||') and line.endswith("exit 1; }")
    assert "if" not in first and "continue-on-error" not in first


def _artifacts(*runs: dict[str, Any], **by_run: list[dict[str, Any]]) -> Any:
    asked: list[str] = []

    def read(*args: str) -> Any:
        if args[0] == "run":
            assert "master" in args and es.WORKFLOW in args
            return list(runs)
        asked.append(args[1])
        return {"artifacts": by_run.get("r" + args[1].split("/runs/")[1].split("/")[0], [])}

    return read


def _art(i: int, at: str, **kw: Any) -> dict[str, Any]:
    return {"id": i, "name": ev.ARTIFACT, "expired": False, "created_at": at, **kw}


def test_every_run_continues_the_newest_evidence_of_a_master_run() -> None:
    def run(i: int, event: str = "workflow_dispatch", branch: str = "master") -> dict[str, Any]:
        return {"databaseId": i, "event": event, "headBranch": branch}

    runs = [run(5, "pull_request"), run(6, branch="x"), run(3, "schedule"), run(4), run(2)]
    arts = {
        "r2": [_art(20, "1")],
        "r3": [_art(30, "2"), _art(31, "3")],  # started again: one per attempt
        "r4": [_art(40, "4", expired=True)],
        "r5": [_art(50, "5")],
        "r6": [_art(60, "6")],
    }
    assert ev.newest(_artifacts(*runs, **arts)) == 31
    assert ev.newest(_artifacts(*runs)) is None
    many = [run(i) for i in range(es.RUN_LIMIT)]
    old = {f"r{i}": [_art(i, "1", expired=True)] for i in range(es.RUN_LIMIT)}
    assert ev.newest(_artifacts(*many, **old)) is None  # after a long pause the samples start again


def test_an_unreadable_lookup_is_no_empty_start(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*a: Any, **k: Any) -> None:
        raise subprocess.CalledProcessError(1, "gh")

    monkeypatch.setattr(es.subprocess, "run", fail)
    assert ev.main() == 1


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
    seal, upload = STEPS[evidence + 1], STEPS[evidence + 2]  # encrypted first (tests/test_seal_artifacts.py)
    assert seal["name"] == "Encrypt the evidence" and seal["if"] == upload["if"]
    assert upload["with"]["name"] == ev.ARTIFACT
    assert upload["if"] == "hashFiles('drop-evidence.json') != ''"
    assert "--evidence-in prev_evidence/drop-evidence.json" in STEPS[evidence]["run"]
    assert "$EV_ARG" in STEPS[evidence]["run"].split("drop_evidence.py")[1]
    assert "sealed/evidence" in upload["with"]["path"] and "__sitemap" in upload["with"]["path"]
    assert "--evidence drop-evidence.json" in STEPS[build]["run"]
    assert '--require-publishable --executes-drops"; fi' in STEPS[build]["run"]
    samples = [s["run"] for s in STEPS if "dead_link_sample.py check" in s.get("run", "")]
    assert len(samples) == 2 and all("--earlier dead_links_evidence.json" in s for s in samples)


def test_an_evidence_only_run_builds_and_publishes_nothing() -> None:
    allowed = ("delta_fetch.py", "drop_evidence.py", "evidence_spacing.py", "seal.py seal drop-evidence.json")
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


def test_the_evidence_is_looked_up_in_every_run_and_not_chosen() -> None:
    step = STEPS[_index("evidence_source.py")]
    assert "if" not in step and "continue-on-error" not in step and "||" not in step["run"].splitlines()[0]
    assert _index("evidence_source.py") < _index("delta_fetch.py")
    assert "evidence_run_id" not in WF[True]["workflow_dispatch"]["inputs"]


def test_an_ordinary_run_does_not_reuse_the_listings_of_the_evidence() -> None:
    lines = STEPS[_index("delta_fetch.py")]["run"].splitlines()
    (at,) = [i for i, x in enumerate(lines) if "prev_evidence/raw" in x]
    assert 'if [ "$EVIDENCE_ONLY" = "true" ]' in lines[at - 2]


def test_a_damaged_evidence_artifact_does_not_stop_the_run(tmp_path: Path) -> None:
    """The real shell step, with a stand-in for ``gh``: the marker it leaves makes the next step start again."""
    import shutil
    import zipfile

    bash, unzip = shutil.which("bash"), shutil.which("unzip")
    if not bash or not unzip:
        pytest.skip("needs bash and unzip")
    run = STEPS[_index("evidence_source.py")]["run"].replace("python scripts/ops/evidence_source.py", "echo 7")
    whole = tmp_path / "ok.zip"
    with zipfile.ZipFile(whole, "w") as z:
        z.writestr("drop-evidence.json", "{}")
        z.writestr("raw/x__sitemap.json.gz", "x")
    empty = tmp_path / "none.zip"
    with zipfile.ZipFile(empty, "w") as z:
        z.writestr("other.txt", "")
    broken = tmp_path / "broken.zip"
    broken.write_bytes(whole.read_bytes()[:40])
    for name, want in (("ok", "{}"), ("none", ""), ("broken", "")):
        cwd = tmp_path / f"run_{name}"
        cwd.mkdir()
        script = f"gh() {{ cat ../{name}.zip; }}\nset -e\n{run}"
        done = subprocess.run([bash, "-c", script], cwd=cwd, capture_output=True, text=True, check=False)
        assert done.returncode == 0, done.stderr
        assert (cwd / "prev_evidence" / "drop-evidence.json").read_text(encoding="utf-8") == want
        assert ("::warning::" in done.stdout) == (name != "ok")
    script = f"gh() {{ return 1; }}\nset -e\n{run}"  # not downloaded is not unreadable: nothing is thrown away
    assert subprocess.run([bash, "-c", script], cwd=tmp_path, capture_output=True, check=False).returncode != 0
