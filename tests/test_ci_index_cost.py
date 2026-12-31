"""CI must not pay for the search index on every run (docs/ops/ci-index-cost.md).

The index is 570 MB and lives in Mumbai: each download to a GitHub runner is billed. Hermetic: no network.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "ci"))

import egress  # noqa: E402
import eval_index as ei  # noqa: E402
import fixture_index as fi  # noqa: E402

GIB = 1024**3


@pytest.fixture(scope="module")
def ci() -> dict[str, Any]:
    data = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    data["on"] = data.pop(True, data.get("on"))
    return data


def _steps(ci: dict[str, Any], job: str) -> dict[str, dict[str, Any]]:
    return {s.get("name") or s["uses"].split("@")[0]: s for s in ci["jobs"][job]["steps"]}


# --- the workflow -------------------------------------------------------------------------------------


def test_only_the_eval_job_can_reach_the_cloud(ci: dict[str, Any]) -> None:
    for name, job in ci["jobs"].items():
        text = json.dumps(job)
        reaches = "google-github-actions" in text or "gs://" in text or "gcloud" in text
        assert reaches == (name == "eval"), name
        assert ("id-token" in job.get("permissions", {})) == (name == "eval"), name


def test_the_backend_job_tests_on_the_fixture_index(ci: dict[str, Any]) -> None:
    names = [s.get("name") for s in ci["jobs"]["backend"]["steps"]]
    build = names.index("Build the fixture index (committed rows, no bucket)")
    assert names.index("Export ONNX encoders (CPU torch, build-time only)") < build < names.index("Test")


def test_a_download_needs_a_cache_miss_and_room_in_the_budget(ci: dict[str, Any]) -> None:
    order = [s.get("name") or s["uses"] for s in ci["jobs"]["eval"]["steps"]]
    steps = _steps(ci, "eval")
    restore, plan = "Restore the index from the Actions cache", "Bucket download budget of the month"
    record, load = "Record the download before it starts", "Download the pinned index (cache miss only)"
    # a bucket that refuses must fail before the record, or failed runs would use up the month's limit
    probe = "Check that the bucket answers and holds the pinned files"
    assert order.index(plan) < order.index(probe) == order.index(record) - 1
    assert steps[probe]["if"] == steps[record]["if"] == steps[load]["if"]
    save, check = "Save the index to the Actions cache", "Check the index against its pin"
    assert [order.index(n) for n in (restore, plan, record, load, check, save)] == sorted(
        order.index(n) for n in (restore, plan, record, load, check, save)
    )
    for name in ("Authenticate to GCP (read-only, index bucket only)", record, load, save):
        assert "steps.budget.outputs.need_bytes != '0'" in steps[name]["if"], name
    assert steps[restore]["with"]["key"] == steps[save]["with"]["key"]
    assert "steps.pin.outputs.key" in steps[restore]["with"]["key"]
    assert "restore-keys" not in steps[restore]["with"]  # an older index is never "good enough"
    assert "steps.budget.outputs.need_bytes" in steps[plan]["env"]["NEED"] and '--need "$NEED"' in steps[plan]["run"]
    assert steps[probe]["run"] == "python scripts/ci/eval_index.py probe"


def test_no_eval_step_may_fail_quietly(ci: dict[str, Any]) -> None:
    for step in ci["jobs"]["eval"]["steps"]:
        assert "continue-on-error" not in step and "|| true" not in step.get("run", ""), step.get("name")
    assert "continue-on-error" not in ci["jobs"]["eval"]


def _run_step(ci: dict[str, Any], name: str, cwd: Path, **env: str) -> subprocess.CompletedProcess[str]:
    bash = shutil.which("bash")
    if not bash or "system32" in bash.lower():
        pytest.skip("no POSIX shell")
    (cwd / "step.sh").write_text(_steps(ci, "eval")[name]["run"], encoding="utf-8", newline="\n")
    full = {**os.environ, "GITHUB_OUTPUT": "out", "GITHUB_STEP_SUMMARY": "sum", **env}
    return subprocess.run([bash, "-e", "step.sh"], cwd=cwd, env=full, capture_output=True, text=True, check=False)


NOT_CACHED = "index not cached; a maintainer must re-run after master's cache is warm"
_GATE = "Without a cached index the bucket is needed (fail closed)"


@pytest.mark.parametrize(
    ("event", "author", "head", "secret", "code"),
    [
        ("pull_request", "dependabot[bot]", "o/r", "", 1),
        ("pull_request", "someone", "fork/r", "", 1),
        ("pull_request", "owner", "o/r", "", 1),
        ("push", "", "", "", 1),
        ("pull_request", "owner", "o/r", "x", 0),
    ],
)
def test_without_index_and_secrets_the_eval_job_fails(
    ci: dict[str, Any], tmp_path: Path, event: str, author: str, head: str, secret: str, code: int
) -> None:
    """A required check that skipped its work must not be green, whoever opened the pull request."""
    done = _run_step(ci, _GATE, tmp_path, EVENT_NAME=event, PR_AUTHOR=author, PR_HEAD_REPO=head, THIS_REPO="o/r",
                     WIF_PROVIDER=secret, WIF_SERVICE_ACCOUNT=secret)  # fmt: skip
    assert done.returncode == code
    assert (NOT_CACHED in done.stdout) == (event == "pull_request" and author != "owner")


def test_a_failed_backend_fails_eval_instead_of_skipping_it(ci: dict[str, Any]) -> None:
    """GitHub counts a skipped job as a passed required check."""
    job = ci["jobs"]["eval"]
    assert job["needs"] == "backend" and job["if"] == "${{ !cancelled() }}"
    first = job["steps"][0]
    assert first["if"] == "needs.backend.result != 'success'" and "exit 1" in first["run"]


@pytest.mark.parametrize(
    ("event", "author", "head", "changed", "seen", "run"),
    [
        ("push", "", "", "true", "", "true"),
        ("push", "", "", "true", "true", "false"),
        ("pull_request", "owner", "o/r", "true", "true", "false"),
        ("pull_request", "owner", "o/r", "false", "", "false"),
        ("pull_request", "someone", "fork/r", "true", "true", "true"),  # its own code could have saved the mark
        ("pull_request", "dependabot[bot]", "o/r", "true", "true", "true"),
        ("workflow_dispatch", "", "", "true", "true", "true"),  # how a maintainer warms master's cache
    ],
)
def test_who_may_skip_on_an_earlier_green_mark(
    ci: dict[str, Any], tmp_path: Path, event: str, author: str, head: str, changed: str, seen: str, run: str
) -> None:
    done = _run_step(ci, "Were these eval inputs already checked?", tmp_path, EVENT_NAME=event, PR_AUTHOR=author,
                     PR_HEAD_REPO=head, THIS_REPO="o/r", CHANGED=changed, SEEN=seen)  # fmt: skip
    assert done.returncode == 0
    assert (tmp_path / "out").read_text(encoding="utf-8").strip() == f"run={run}"


def test_a_maintainer_can_warm_the_cache_by_hand(ci: dict[str, Any]) -> None:
    assert set(ci["on"]) == {"pull_request", "push", "workflow_dispatch"}
    assert "github.event_name" in ci["concurrency"]["group"]  # it must not cancel a push run on master
    deploy = yaml.safe_load((ROOT / ".github/workflows/deploy.yml").read_text(encoding="utf-8"))
    assert "github.event.workflow_run.event == 'push'" in deploy["jobs"]["deploy"]["if"]  # and it must not deploy


def test_no_working_eval_run_can_skip_its_checks(ci: dict[str, Any]) -> None:
    """Once the job decided to work, its checks depend on that decision alone, not on a second way out."""
    steps = _steps(ci, "eval")
    for name in ("Check the index against its pin", "ONNX equivalence gate", "Relevance regression gate",
                 "Index tests and statistical checks on the real index", "Save the green mark"):  # fmt: skip
        assert steps[name]["if"] == "steps.go.outputs.run == 'true'", name
    assert steps[_GATE]["if"] == "steps.go.outputs.run == 'true' && steps.budget.outputs.need_bytes != '0'"


def test_every_step_after_the_decision_obeys_it(ci: dict[str, Any]) -> None:
    names = [s.get("name") for s in ci["jobs"]["eval"]["steps"]]
    later = ci["jobs"]["eval"]["steps"][names.index("Were these eval inputs already checked?") + 1 :]
    assert later
    for step in later:
        assert "steps.go.outputs.run == 'true'" in step["if"], step.get("name")


def test_the_eval_job_runs_every_index_test_on_the_real_index(ci: dict[str, Any]) -> None:
    run = _steps(ci, "eval")["Index tests and statistical checks on the real index"]["run"]
    # requires_full_index is named too: backend skips those, so a test that lost its other mark would run nowhere
    assert "(requires_index or requires_full_index or eval_statistical) and not requires_ollama" in run


def test_superseded_runs_are_cancelled(ci: dict[str, Any]) -> None:
    assert ci["concurrency"]["cancel-in-progress"] is True
    assert "github.ref" in ci["concurrency"]["group"]


def test_bytes_are_reported_on_every_eval_run_even_a_failed_one(ci: dict[str, Any]) -> None:
    step = _steps(ci, "eval")["Report bytes downloaded from the bucket"]
    assert "always()" in step["if"]
    assert "egress.py report" in step["run"]


def test_a_run_over_the_limit_does_not_leave_a_green_mark(ci: dict[str, Any]) -> None:
    """Otherwise re-running the failed job would find the mark, skip everything and pass."""
    steps = ci["jobs"]["eval"]["steps"]
    assert steps[-1]["name"] == "Save the green mark" and "always()" not in steps[-1]["if"]
    assert [s.get("name") for s in steps].index("Report bytes downloaded from the bucket") < len(steps) - 1


# requires_ollama tests never run in CI.
_OTHER_JOBS = ("requires_index", "eval_statistical", "requires_ollama")
# Passes the path only as a string that must be refused; reads nothing.
_READS_NOTHING = {"test_relative_and_nonexistent_paths_exit"}


def _unmarked_index_tests(source: str) -> list[str]:
    """Tests that read the built index, directly or through a helper or fixture of the file, without the mark."""
    tree = ast.parse(source)
    paths = {"data/processed", "data/processed/unified"}

    def reads(node: ast.AST, names: set[str]) -> bool:
        return any(
            (isinstance(n, ast.Constant) and n.value in paths)
            or (isinstance(n, ast.BinOp) and "'data' / 'processed'" in (s := ast.unparse(n)) and "tmp" not in s)
            or (isinstance(n, ast.Name) and n.id in names)
            or (isinstance(n, ast.arg) and n.arg in names)
            for n in ast.walk(node)
        )

    funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)]
    names: set[str] = set()
    for _ in range(len(funcs) + 1):
        known = len(names)
        names |= {t.id for n in tree.body if isinstance(n, ast.Assign) and reads(n.value, names)
                  for t in n.targets if isinstance(t, ast.Name)}  # fmt: skip
        names |= {f.name for f in funcs if not f.name.startswith("test_") and reads(f, names)}
        if len(names) == known:
            break
    marked = {f for n in ast.walk(tree) if isinstance(n, ast.ClassDef)
              and any("requires_index" in ast.unparse(d) for d in n.decorator_list) for f in ast.walk(n)}  # fmt: skip
    whole_file = any(isinstance(n, ast.Assign) and "pytestmark" in ast.unparse(n) and "requires_index" in ast.unparse(n)
                     for n in tree.body)  # fmt: skip
    return [
        f.name
        for f in funcs
        if f.name.startswith("test_") and f.name not in _READS_NOTHING and reads(f, names) and not whole_file and f not in marked
        and not any(m in ast.unparse(d) for d in f.decorator_list for m in _OTHER_JOBS)
    ]  # fmt: skip


def test_no_test_reads_the_index_without_the_mark() -> None:
    """Without the mark it would run on the fixture index in backend and never on the real one."""
    found = {
        p.name: names
        for p in sorted((ROOT / "tests").glob("test_*.py"))
        if p.name not in {"test_ci_index_cost.py"}
        and (names := _unmarked_index_tests(p.read_text(encoding="utf-8")))
    }
    assert found == {}


def test_the_mark_guard_follows_fixtures() -> None:
    src = 'D = Path("data/processed")\n@pytest.fixture\ndef grid():\n    return D\ndef test_a(grid): pass\ndef test_b(): pass\n'
    assert _unmarked_index_tests(src) == ["test_a"]
    assert _unmarked_index_tests(src.replace("def test_a", "@pytest.mark.requires_index\ndef test_a")) == []


def test_the_mark_guard_sees_a_path_built_from_parts() -> None:
    src = 'D = ROOT / "data" / "processed" / "unified"\ndef test_a():\n    D.stat()\ndef test_b(tmp_path):\n    tmp_path / "data" / "processed"\n'
    assert _unmarked_index_tests(src) == ["test_a"]


# --- when the eval runs --------------------------------------------------------------------------------


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q", "-b", "master")
    for name in ("src/a.py", "docs/x.md", "README.md", "evals/index_pin.json", "frontend/p.ts"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("1", encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "one")
    return tmp_path


def _change(repo: Path, name: str, text: str = "2") -> None:
    (repo / name).parent.mkdir(parents=True, exist_ok=True)
    (repo / name).write_text(text, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", name)


@pytest.mark.parametrize("name", ["docs/x.md", "README.md", "frontend/p.ts", "reports/r.json", "evals/rule.md"])
def test_a_change_without_eval_inputs_does_not_run_the_eval(repo: Path, name: str) -> None:
    before = ei.inputs_digest(repo)
    _change(repo, name)
    assert ei.inputs_digest(repo) == before
    assert ei.changed_inputs(repo, "HEAD^1") == []


@pytest.mark.parametrize(
    "name",
    ["src/a.py", "evals/index_pin.json", "tests/test_x.py", "config.yaml", "new_folder/f.bin", ".github/workflows/ci.yml",
     "api/main.py", "brands/x/brand.yaml", "scripts/eval_gate.py", "eval/run.py", "Dockerfile", "requirements.txt",
     "requirements-export.txt", "pyproject.toml"],
)
def test_any_other_change_runs_it_unknown_paths_included(repo: Path, name: str) -> None:
    before = ei.inputs_digest(repo)
    _change(repo, name)
    assert ei.inputs_digest(repo) != before
    assert ei.changed_inputs(repo, "HEAD^1") == [name]


def test_updating_a_branch_with_a_docs_only_master_keeps_the_same_inputs(repo: Path) -> None:
    _git(repo, "checkout", "-qb", "work")
    _change(repo, "src/a.py", "mine")
    before = ei.inputs_digest(repo)
    _git(repo, "checkout", "-q", "master")
    _change(repo, "docs/x.md", "theirs")
    _git(repo, "checkout", "-q", "work")
    _git(repo, "merge", "-q", "--no-edit", "master")
    assert ei.inputs_digest(repo) == before


def test_removing_or_renaming_an_input_counts_as_a_change(repo: Path) -> None:
    before = ei.inputs_digest(repo)
    _git(repo, "mv", "src/a.py", "docs/a.md")
    _git(repo, "commit", "-qm", "mv")
    assert ei.inputs_digest(repo) != before
    assert "src/a.py" in ei.changed_inputs(repo, "HEAD^1")


def test_every_tracked_code_file_is_an_eval_input() -> None:
    """Checked on the repository itself, so a new entry in the exclusion list cannot hide product code."""
    code = {".py", ".yaml", ".yml", ".toml", ".txt", ".json", ".jsonl", ".ini", ".sql"}
    skipped = {"docs", "reports", "frontend", "ops", ".github"}
    files = [p for p in ROOT.rglob("*") if p.suffix in code and p.is_file()] if not (ROOT / ".git").exists() else [
        ROOT / n for n in subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True)
        .stdout.decode("utf-8").split("\0") if n and Path(n).suffix in code]  # fmt: skip
    names = [p.relative_to(ROOT).as_posix() for p in files]
    assert len(names) > 300
    assert [n for n in names if n.split("/")[0] not in skipped and not ei.is_input(n)] == []


# --- the pin -------------------------------------------------------------------------------------------


def test_the_committed_pin_names_the_served_index() -> None:
    pin = ei.load_pin()
    assert sum(f["size"] for f in pin["files"]) == 570_423_096
    assert {Path(f["path"]).name for f in pin["files"]} == {
        "bm25.pkl", "bm25_article_ids.npy", "catalogue.parquet", "dense.faiss", "dense_article_ids.npy",
        "clip.faiss", "clip_article_ids.npy",
    }  # fmt: skip
    assert all(len(f["sha256"]) == 64 and int(f["generation"]) > 0 for f in pin["files"])


def _pin(*files: tuple[str, bytes]) -> dict[str, Any]:
    return {
        "build_id": "b1",
        "bucket": "bkt",
        "files": [
            {"key": f"k/{p}", "path": p, "size": len(b), "generation": "7", "sha256": hashlib.sha256(b).hexdigest()}
            for p, b in files
        ],
    }


def test_the_cache_key_changes_with_any_pinned_file() -> None:
    a, b = _pin(("u/x", b"one")), _pin(("u/x", b"two"))
    assert ei.cache_key(a) != ei.cache_key(b)
    assert ei.cache_key(a).startswith("search-index-b1-")
    assert ei.cache_key(a) == ei.cache_key(json.loads(json.dumps(a)))


def test_missing_lists_absent_and_altered_files(tmp_path: Path) -> None:
    pin = _pin(("u/a", b"one"), ("u/b", b"two"), ("u/c", b"six"))
    (tmp_path / "u").mkdir()
    (tmp_path / "u/a").write_bytes(b"one")
    (tmp_path / "u/b").write_bytes(b"tw0")
    assert [f["path"] for f in ei.missing(pin, tmp_path)] == ["u/b", "u/c"]


class FakeBucket:
    def __init__(self, data: dict[str, bytes]) -> None:
        self.data, self.asked = data, []

    def blob(self, key: str, generation: int) -> Any:
        self.asked.append((key, generation))
        data = self.data[key]

        class Blob:
            def download_to_filename(self, name: str) -> None:
                Path(name).write_bytes(data)

        return Blob()


def test_probe_reads_metadata_and_names_a_replaced_file() -> None:
    class Meta:
        def get_blob(self, key: str, generation: int) -> Any:
            assert generation == 7  # the pinned one, not whatever is newest
            return None if key == "k/u/b" else type("Blob", (), {"size": 3})()

    assert ei.probe(_pin(("u/a", b"one"), ("u/b", b"two"), ("u/c", b"four")), Meta()) == ["k/u/b", "k/u/c"]


@pytest.mark.parametrize(("gone", "code"), [([], 0), (["k/u/b"], 1)])
def test_the_probe_command_fails_when_a_file_is_gone(monkeypatch: pytest.MonkeyPatch, gone: list[str], code: int) -> None:
    monkeypatch.setattr(ei, "probe", lambda pin: gone)
    assert ei.main(["probe"]) == code


def test_download_fetches_only_what_is_missing_at_the_pinned_generation(tmp_path: Path) -> None:
    pin = _pin(("u/a", b"one"), ("u/b", b"two"))
    (tmp_path / "u").mkdir()
    (tmp_path / "u/a").write_bytes(b"one")
    bucket = FakeBucket({"k/u/b": b"two"})
    assert ei.download(pin, tmp_path, bucket) == 3
    assert bucket.asked == [("k/u/b", 7)]
    assert ei.missing(pin, tmp_path) == []


def test_a_download_that_does_not_match_the_pin_is_refused_and_not_left_behind(tmp_path: Path) -> None:
    pin = _pin(("u/a", b"one"))
    with pytest.raises(SystemExit, match="does not match"):
        ei.download(pin, tmp_path, FakeBucket({"k/u/a": b"bad"}))
    assert not (tmp_path / "u/a").exists()


# --- the monthly budget ----------------------------------------------------------------------------------


def _artifact(name: str, created: str) -> dict[str, str]:
    return {"name": name, "created_at": created}


def test_month_total_counts_only_download_records_of_this_utc_month() -> None:
    pages = [
        [_artifact("bucket-egress-100-1-1-eval", "2026-12-31T23:00:00Z"), _artifact("build", "2026-12-30T00:00:00Z")],
        [_artifact("bucket-egress-20-2-1-seed", "2026-12-01T00:00:00Z"), _artifact("bucket-egress-9-3-1-eval", "2026-11-30T23:59:59Z")],
        [_artifact("bucket-egress-5000-4-1-eval", "2026-11-01T00:00:00Z")],
    ]
    seen: list[int] = []

    def page(n: int) -> list[dict[str, str]]:
        seen.append(n)
        return pages[n - 1]

    assert egress.month_total(page, "2026-12") == 120
    assert seen == [1, 2]  # newest first: an older month ends the search


def test_a_record_with_an_unreadable_size_stops_the_run() -> None:
    with pytest.raises(egress.LedgerError):
        egress.month_total(lambda n: [_artifact("bucket-egress-lots-1-1-eval", "2026-12-02T00:00:00Z")], "2026-12")


@pytest.mark.parametrize(
    ("so_far", "need", "ok"),
    [(0, 0, True), (5 * GIB - 1, 1, True), (5 * GIB, 1, False), (5 * GIB + 1, 0, False), (4 * GIB, 2 * GIB, False)],
)
def test_the_limit_is_five_gib_a_month(so_far: int, need: int, ok: bool) -> None:
    assert egress.LIMIT == 5 * GIB
    assert egress.within(so_far, need) is ok


def test_plan_refuses_a_download_over_the_limit(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(egress, "month_total", lambda page, month: 5 * GIB)
    assert egress.main(["plan", "--need", "1"]) == 1
    assert "::error" in capsys.readouterr().out


def test_an_unreadable_ledger_stops_the_download(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(page: Any, month: str) -> int:
        raise egress.LedgerError("no answer")

    monkeypatch.setattr(egress, "month_total", broken)
    assert egress.main(["plan", "--need", "1"]) == 1


@pytest.mark.parametrize(("code", "out"), [(1, ""), (1, '{"artifacts": []}'), (0, ""), (0, "{}"), (0, "<html>")])
def test_no_answer_from_github_is_not_an_empty_ledger(monkeypatch: pytest.MonkeyPatch, code: int, out: str) -> None:
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setattr(egress.subprocess, "run", lambda cmd, **_: subprocess.CompletedProcess(cmd, code, out, "x"))
    with pytest.raises(egress.LedgerError):
        egress.github_page(1)


# --- the fixture index -------------------------------------------------------------------------------------


def test_fixture_rows_are_complete_and_unique() -> None:
    df = fi.fixture_catalogue()
    assert 200 <= len(df) <= 500
    assert df["article_id"].is_unique
    assert df["store"].notna().all() and df["search_text"].str.len().min() > 10


def test_a_real_index_is_never_overwritten(tmp_path: Path) -> None:
    (tmp_path / "unified").mkdir()
    (tmp_path / "unified/catalogue.parquet").write_bytes(b"real")
    with pytest.raises(SystemExit, match="real index"):
        fi.build(tmp_path)
    assert (tmp_path / "unified/catalogue.parquet").read_bytes() == b"real"
