"""Storage hygiene (docs/ops/storage-hygiene.md): what may be deleted, and that nothing here deletes by itself."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "ops"))

import prune_revisions as pr  # noqa: E402


def _revisions(n: int) -> list[dict[str, Any]]:
    return [
        {
            "metadata": {
                "name": f"svc-{i:03}",
                "creationTimestamp": f"2026-12-{i:02}T00:00:00Z",
                "labels": {"serving.knative.dev/service": "svc"},
            }
        }
        for i in range(1, n + 1)
    ]


SERVICE: dict[str, Any] = {
    "metadata": {"name": "svc"},
    "status": {
        "traffic": [{"revisionName": "svc-006", "percent": 100}, {"revisionName": "svc-002", "tag": "old"}],
        "latestReadyRevisionName": "svc-010",
        "latestCreatedRevisionName": "svc-010",
    },
}


def test_serving_tagged_rollback_and_newest_revisions_stay() -> None:
    # 007 to 010 are failed deploys: they are newer than the rollback target 005 and must not push it out
    assert pr.removable(SERVICE, _revisions(10), "svc-005", 2) == ["svc-001", "svc-003", "svc-004", "svc-007"]
    assert pr.removable(SERVICE, _revisions(10), "svc-005", 50) == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda s, r: s["status"].update(traffic=[]), "no revision serves"),
        (lambda s, r: r.pop(5), "incomplete"),
        (lambda s, r: r.pop(4), "incomplete"),  # the rollback revision itself
        (lambda s, r: s.pop("status"), "unreadable"),
        (lambda s, r: s["status"].update(traffic=["x"]), "unreadable"),
        (lambda s, r: r[0]["metadata"].update(name="x; rm"), "unexpected"),
        (lambda s, r: r[0]["metadata"].update(creationTimestamp=None), "unexpected"),
        (lambda s, r: r[0]["metadata"]["labels"].update({"serving.knative.dev/service": "other"}), "another service"),
        (lambda s, r: s["status"]["traffic"][0].update(revisionName="svc-005"), "is serving"),
    ],
)
def test_unsafe_input_is_refused(change: Any, message: str) -> None:
    service, revisions = copy.deepcopy(SERVICE), _revisions(10)
    change(service, revisions)
    with pytest.raises(pr.PruneError, match=message):
        pr.removable(service, revisions, "svc-005", 5)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
def test_the_command_line_only_prints(encoding: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "s.json").write_text(json.dumps(SERVICE), encoding=encoding)
    (tmp_path / "r.json").write_text(json.dumps(_revisions(10)), encoding=encoding)
    argv = ["--service-json", str(tmp_path / "s.json"), "--revisions-json", str(tmp_path / "r.json"), "--rollback", "svc-005"]
    argv += ["--keep", "2", "--region", "r", "--project", "p", "--account", "a"]
    assert pr.main(argv) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "Nothing has been deleted" in lines[0]
    assert lines[1] == "gcloud run revisions delete svc-001 --region=r --project=p --account=a --quiet"
    assert "subprocess" not in (ROOT / "scripts/ops/prune_revisions.py").read_text(encoding="utf-8")
    (tmp_path / "r.json").write_text("[]", encoding="utf-8")
    assert pr.main(argv) == 2


def test_run_sources_rule_deletes_after_a_day_and_nothing_else() -> None:
    rule = json.loads((ROOT / "scripts/ops/run_sources_lifecycle.json").read_text(encoding="utf-8"))
    assert rule == {"rule": [{"action": {"type": "Delete"}, "condition": {"age": 1}}]}


def test_no_workflow_uses_these_files() -> None:
    for wf in (ROOT / ".github/workflows").glob("*.yml"):
        text = wf.read_text(encoding="utf-8")
        assert "prune_revisions" not in text and "run_sources_lifecycle" not in text, wf.name
