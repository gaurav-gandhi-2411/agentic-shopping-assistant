"""CI must never pay for the search index (docs/ops/ci-index-cost.md).

It comes from the Actions cache or from a private Hugging Face dataset. Hermetic: no network.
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

_GATE = "HF_TOKEN is needed (fail closed)"
_LOAD = "Download the pinned index from Hugging Face (cache miss only)"
_OPEN, _SEAL = "Decrypt the cached index", "Encrypt the index for the cache"


@pytest.fixture(scope="module")
def ci() -> dict[str, Any]:
    data = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    data["on"] = data.pop(True, data.get("on"))
    return data


def _steps(ci: dict[str, Any], job: str) -> dict[str, dict[str, Any]]:
    return {s.get("name") or s["uses"].split("@")[0]: s for s in ci["jobs"][job]["steps"]}


# --- the workflow -------------------------------------------------------------------------------------


def test_no_job_can_reach_google_and_only_eval_gets_the_token(ci: dict[str, Any]) -> None:
    for name, job in ci["jobs"].items():
        text = json.dumps(job)
        assert not any(w in text for w in ("google-github-actions", "gs://", "gcloud", "secrets.WIF")), name
        assert "id-token" not in job.get("permissions", {}), name
        assert ("secrets.HF_TOKEN" in text) == (name == "eval"), name
    holders = [n for n, s in _steps(ci, "eval").items() if "HF_TOKEN" in s.get("env", {})]
    assert holders == [_GATE, "Name the pinned index", _OPEN, _LOAD, _SEAL]
    names = [s.get("name") for s in ci["jobs"]["eval"]["steps"]]
    assert names.index(_SEAL) < names.index("Install dependencies")  # no new dependency ever runs next to the token


def test_the_backend_job_tests_on_the_fixture_index(ci: dict[str, Any]) -> None:
    names = [s.get("name") for s in ci["jobs"]["backend"]["steps"]]
    build = names.index("Build the fixture index (committed rows, no bucket)")
    assert names.index("Export ONNX encoders (CPU torch, build-time only)") < build < names.index("Test")


def test_a_download_needs_a_cache_miss_and_the_token(ci: dict[str, Any]) -> None:
    order = [s.get("name") or s["uses"] for s in ci["jobs"]["eval"]["steps"]]
    steps = _steps(ci, "eval")
    restore, save = "Restore the encrypted index from the Actions cache", "Save the encrypted index to the Actions cache"
    wanted = ["No bucket download this month", _GATE, "Install what opens the index", "Name the pinned index", restore,
              _OPEN, _LOAD, "Check the index against its pin", _SEAL, save, "Install dependencies"]  # fmt: skip
    assert [n for n in order if n in wanted] == wanted
    for name in (_LOAD, _SEAL, save):
        assert steps[name]["if"] == "steps.go.outputs.run == 'true' && steps.left.outputs.need_bytes != '0'", name
    assert steps[restore]["with"] == steps[save]["with"]
    assert steps[restore]["with"]["key"] == "${{ steps.pin.outputs.key }}"  # no restore-keys: an older index never does
    assert steps["No bucket download this month"]["run"] == "python scripts/ci/egress.py plan --need 0"


def test_the_index_is_cached_only_encrypted() -> None:
    """Anyone who can open a pull request can read a cache of master. Every cached path is on this list, or it fails.
    Artifacts: tests/test_seal_artifacts.py."""
    assert ei.SEALED.relative_to(ROOT).as_posix() == "data/processed/index-cache"
    cached: list[str] = []
    for path in sorted((ROOT / ".github/workflows").glob("*.y*ml")):
        for job in yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"].values():
            for step in job.get("steps", []):
                if "actions/cache" in step.get("uses", ""):
                    cached += str(step["with"]["path"]).splitlines()
    assert cached.count("data/processed/index-cache") == 4
    assert set(cached) <= {"data/processed/index-cache", "~/.cache/pip", "eval-ok", "onnx_models", "${{ runner.temp }}/canary-state"}


def test_nothing_from_the_pull_request_is_installed_before_the_token_is_used(ci: dict[str, Any]) -> None:
    eval_job = ci["jobs"]["eval"]
    assert json.dumps(eval_job).count("secrets.HF_TOKEN") == 5  # five steps, never the whole job
    assert "env" not in eval_job and "HF_TOKEN" not in json.dumps(ci.get("env", {}))
    packages = _steps(ci, "eval")["Install what opens the index"]["run"].removeprefix("pip install ").split()
    assert packages and all("==" in p for p in packages)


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


_WHY = {
    "fork": "a fork pull request cannot read the private index",
    "bot": "the Dependabot secret HF_TOKEN is missing",
    "repo": "the repository secret HF_TOKEN is missing",
}


@pytest.mark.parametrize(
    ("event", "author", "head", "secret", "why"),
    [
        ("pull_request", "dependabot[bot]", "o/r", "", "bot"),
        ("pull_request", "someone", "fork/r", "", "fork"),
        ("pull_request", "owner", "o/r", "", "repo"),
        ("push", "", "", "", "repo"),
        ("pull_request", "owner", "o/r", "x", ""),
        ("pull_request", "dependabot[bot]", "o/r", "x", ""),
    ],
)
def test_without_the_secret_the_eval_job_fails(
    ci: dict[str, Any], tmp_path: Path, event: str, author: str, head: str, secret: str, why: str
) -> None:
    """A required check that skipped its work must not be green, whoever opened the pull request."""
    done = _run_step(ci, _GATE, tmp_path, EVENT_NAME=event, PR_AUTHOR=author, PR_HEAD_REPO=head, THIS_REPO="o/r",
                     HF_TOKEN=secret)  # fmt: skip
    assert done.returncode == (1 if why else 0)
    assert [k for k, text in _WHY.items() if text in done.stdout] == ([why] if why else [])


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
        # Unchanged inputs only say the result equals master's, not that master's was green: run unless a mark says so.
        ("pull_request", "owner", "o/r", "false", "", "true"),
        ("pull_request", "owner", "o/r", "false", "true", "false"),
        ("pull_request", "dependabot[bot]", "o/r", "false", "", "true"),
        ("pull_request", "dependabot[bot]", "o/r", "false", "true", "true"),
        ("pull_request", "someone", "fork/r", "false", "true", "true"),  # then fails at the HF_TOKEN gate
        ("push", "", "", "false", "", "true"),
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


def test_only_a_run_that_passed_everything_leaves_a_green_mark(ci: dict[str, Any]) -> None:
    """Otherwise re-running the failed job would find the mark, skip everything and pass."""
    steps = ci["jobs"]["eval"]["steps"]
    assert steps[-1]["name"] == "Save the green mark" and not any("always()" in s.get("if", "") for s in steps)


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
    assert len(pin["revision"]) == 40 and pin["repo"].endswith("/asa-ci-indices")  # a commit, never a branch


def _pin(*files: tuple[str, bytes]) -> dict[str, Any]:
    return {
        "build_id": "b1",
        "repo": "o/ds",
        "revision": "c" * 40,
        "files": [
            {"key": f"k/{p}", "path": p, "size": len(b), "generation": "7", "sha256": hashlib.sha256(b).hexdigest()}
            for p, b in files
        ],
    }


def test_the_cache_key_changes_with_any_pinned_file() -> None:
    a, b = _pin(("u/x", b"one")), _pin(("u/x", b"two"))
    assert ei.cache_key(a, "t1") != ei.cache_key(b, "t1")
    assert ei.cache_key(a, "t1") != ei.cache_key(a, "t2")  # a new token gets its own entry
    assert ei.cache_key(a, "t1").startswith("search-index-enc1-b1-")
    assert ei.cache_key(a, "t1") == ei.cache_key(json.loads(json.dumps(a)), "t1")


def test_the_cache_name_gives_nothing_away_about_the_key() -> None:
    name = ei.cache_key(_pin(), "a-token")
    assert "a-token" not in name and ei._derive("a-token", "encryption").hex()[:16] not in name


@pytest.fixture
def cached(tmp_path: Path) -> tuple[dict[str, Any], Path]:
    """Two files, encrypted with the token 'right'."""
    pin = _pin(("u/a", b"first file"), ("v/b", b"second file"))
    for p, b in (("u/a", b"first file"), ("v/b", b"second file")):
        (tmp_path / "data" / p).parent.mkdir(parents=True)
        (tmp_path / "data" / p).write_bytes(b)
    ei.encrypt(pin, tmp_path / "data", tmp_path / "sealed", "right")
    return pin, tmp_path


def test_the_right_token_restores_every_file(cached: tuple[dict[str, Any], Path]) -> None:
    pin, tmp = cached
    assert ei.decrypt(pin, tmp / "new", tmp / "sealed", "right") == 2
    assert ei.missing(pin, tmp / "new") == []


def test_a_wrong_token_restores_nothing(cached: tuple[dict[str, Any], Path]) -> None:
    pin, tmp = cached
    assert ei.decrypt(pin, tmp / "new", tmp / "sealed", "wrong") == 0
    assert not (tmp / "new").exists()


def test_the_cache_holds_no_plain_text_and_never_the_same_bytes_twice(cached: tuple[dict[str, Any], Path]) -> None:
    pin, tmp = cached
    first = {p.name: p.read_bytes() for p in (tmp / "sealed").iterdir()}
    assert len(first) == 2 and not any(b"file" in b for b in first.values())
    ei.encrypt(pin, tmp / "data", tmp / "sealed", "right")
    assert all(p.read_bytes() != first[p.name] for p in (tmp / "sealed").iterdir())


@pytest.mark.parametrize("damage", ["flip", "cut", "swap"])
def test_damaged_or_swapped_cache_files_count_as_absent(cached: tuple[dict[str, Any], Path], damage: str) -> None:
    pin, tmp = cached
    one, two = tmp / "sealed/u__a.enc", tmp / "sealed/v__b.enc"
    good = one.read_bytes()
    one.write_bytes({"flip": good[:-1] + bytes([good[-1] ^ 1]), "cut": good[:5], "swap": two.read_bytes()}[damage])
    assert ei.decrypt(pin, tmp / "new", tmp / "sealed", "right") == 1
    assert [f["path"] for f in ei.missing(pin, tmp / "new")] == ["u/a"]


def test_two_files_with_the_same_content_are_both_restored(tmp_path: Path) -> None:
    """The real index has such a pair: the article ids of the text and of the image vectors."""
    pin = _pin(("u/ids", b"same"), ("v/ids", b"same"))
    for f in pin["files"]:
        (tmp_path / "data" / f["path"]).parent.mkdir(parents=True)
        (tmp_path / "data" / f["path"]).write_bytes(b"same")
    ei.encrypt(pin, tmp_path / "data", tmp_path / "sealed", "t")
    assert ei.decrypt(pin, tmp_path / "new", tmp_path / "sealed", "t") == 2
    assert ei.missing(pin, tmp_path / "new") == []


def test_an_index_that_differs_from_the_pin_is_never_cached(cached: tuple[dict[str, Any], Path]) -> None:
    pin, tmp = cached
    (tmp / "data/u/a").write_bytes(b"other")
    with pytest.raises(SystemExit, match="nothing is cached"):
        ei.encrypt(pin, tmp / "data", tmp / "sealed2", "right")
    assert not (tmp / "sealed2").exists()


@pytest.mark.parametrize("command", ["pin", "encrypt", "decrypt", "download"])
def test_no_command_opens_the_index_without_the_token(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: str) -> None:
    monkeypatch.setenv("HF_TOKEN", " ")
    monkeypatch.setattr(ei, "DATA", tmp_path)
    with pytest.raises(SystemExit, match="HF_TOKEN is missing"):
        ei.main([command])


def test_missing_lists_absent_and_altered_files(tmp_path: Path) -> None:
    pin = _pin(("u/a", b"one"), ("u/b", b"two"), ("u/c", b"six"))
    (tmp_path / "u").mkdir()
    (tmp_path / "u/a").write_bytes(b"one")
    (tmp_path / "u/b").write_bytes(b"tw0")
    assert [f["path"] for f in ei.missing(pin, tmp_path)] == ["u/b", "u/c"]


class FakeHub:
    """Writes what the dataset would return, like ``hf_hub_download(local_dir=...)``."""

    def __init__(self, data: dict[str, bytes]) -> None:
        self.data, self.asked = data, []

    def __call__(self, pin: dict[str, Any], key: str, folder: Path) -> Path:
        self.asked.append(key)
        path = folder / key
        path.parent.mkdir(parents=True)
        path.write_bytes(self.data[key])
        return path


def test_download_fetches_only_what_is_missing(tmp_path: Path) -> None:
    pin = _pin(("u/a", b"one"), ("u/b", b"two"))
    (tmp_path / "u").mkdir()
    (tmp_path / "u/a").write_bytes(b"one")
    hub = FakeHub({"k/u/b": b"two"})
    assert ei.download(pin, tmp_path, hub) == 3
    assert hub.asked == ["k/u/b"] and ei.missing(pin, tmp_path) == []
    assert sorted(p.name for p in tmp_path.iterdir()) == ["u"]  # no temporary folder stays behind


def test_a_download_that_does_not_match_the_pin_is_refused_and_not_left_behind(tmp_path: Path) -> None:
    pin = _pin(("u/a", b"one"))
    with pytest.raises(SystemExit, match="does not match"):
        ei.download(pin, tmp_path, FakeHub({"k/u/a": b"bad"}))
    assert not (tmp_path / "u/a").exists() and sorted(p.name for p in tmp_path.iterdir()) == ["u"]


def test_the_download_asks_for_the_pinned_commit_with_the_token(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: dict[str, Any] = {}

    def fake(repo: str, key: str, **kw: Any) -> str:
        seen.update(kw, repo=repo, key=key)
        return str(tmp_path / "x")

    monkeypatch.setitem(sys.modules, "huggingface_hub", type("M", (), {"hf_hub_download": staticmethod(fake)}))
    monkeypatch.setenv("HF_TOKEN", "t")
    assert ei.fetch_from_hf(_pin(), "k/u/a", tmp_path) == tmp_path / "x"
    assert seen == {"repo": "o/ds", "key": "k/u/a", "repo_type": "dataset", "revision": "c" * 40, "token": "t", "local_dir": tmp_path}


def test_a_refused_token_gives_a_clear_message_without_details(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def refuse(*_: Any, **kw: Any) -> str:
        raise RuntimeError(f"401 for {kw['token']}")

    monkeypatch.setitem(sys.modules, "huggingface_hub", type("M", (), {"hf_hub_download": staticmethod(refuse)}))
    monkeypatch.setenv("HF_TOKEN", "private-value")
    with pytest.raises(SystemExit, match="is HF_TOKEN valid") as stop:
        ei.fetch_from_hf(_pin(), "k/u/a", tmp_path)
    assert "private-value" not in str(stop.value)


def test_without_the_token_nothing_is_tried(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)  # an import would fail: it must stop before
    with pytest.raises(SystemExit, match="HF_TOKEN is missing"):
        ei.fetch_from_hf(_pin(), "k/u/a", tmp_path)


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


@pytest.mark.parametrize(("so_far", "need", "code"), [(0, 0, 0), (0, 1, 1), (1, 0, 1), (570_423_096, 0, 1)])
def test_the_limit_is_zero(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], so_far: int, need: int, code: int) -> None:
    assert egress.LIMIT == 0
    monkeypatch.setattr(egress, "month_total", lambda page, month: so_far)
    assert egress.main(["plan", "--need", str(need)]) == code
    assert ("::error" in capsys.readouterr().out) == bool(code)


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
