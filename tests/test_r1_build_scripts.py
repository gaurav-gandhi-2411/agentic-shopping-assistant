"""Offline checks for the R1 build scripts in evals/r1/build_scripts/.

Assertions compare hashes and booleans only, so query text (including the held-out set) is never
printed in test output.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

R1_DIR = Path(__file__).resolve().parents[1] / "evals" / "r1"
BUILD_DIR = R1_DIR / "build_scripts"
SPLIT_OUTPUTS = ("dev_120.jsonl", "heldout_180.jsonl", "split_manifest.json")
MACHINE_PATH = re.compile(
    r"(?<![A-Za-z])[A-Za-z]:[\\/]"  # drive path (the lookbehind skips http://)
    r"|Users|AppData|scratchpad"
    r"|/home/\w"  # POSIX user directory
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_split(work_dir: Path) -> int:
    proc = subprocess.run(
        [sys.executable, str(BUILD_DIR / "split.py"), "--work-dir", str(work_dir)],
        capture_output=True,
        check=False,
        cwd=work_dir if work_dir.is_dir() else None,
    )
    return proc.returncode


def test_split_reproduces_committed_files_byte_for_byte(tmp_path: Path) -> None:
    shutil.copyfile(R1_DIR / "final_300.jsonl", tmp_path / "final_300.jsonl")

    assert _run_split(tmp_path) == 0

    for name in SPLIT_OUTPUTS:
        assert _sha256(tmp_path / name) == _sha256(R1_DIR / name), name


def test_build_scripts_hold_no_machine_paths() -> None:
    files = [p for p in BUILD_DIR.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    assert files

    offenders = [
        f"{path.name}:{number}"
        for path in files
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if MACHINE_PATH.search(line)
    ]

    assert offenders == []


def test_committed_files_match_readme_pins() -> None:
    readme = (R1_DIR / "README.md").read_text(encoding="utf-8")
    pins = dict(re.findall(r"^\| `([^`]+)` \| [^|]+ \| `([0-9a-f]{64})` \|", readme, re.M))

    assert sorted(pins) == sorted(("final_300.jsonl", "judge_prompt.txt", *SPLIT_OUTPUTS))
    for name, pinned in pins.items():
        assert _sha256(R1_DIR / name) == pinned, name


def _load_common(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("r1_build_common", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("relative", ["", "build_scripts", "build_scripts/out"])
def test_parse_cli_refuses_work_dir_inside_frozen_directory(relative: str) -> None:
    common = _load_common(BUILD_DIR / "common.py")

    with pytest.raises(SystemExit):
        common.parse_cli("test", ["--work-dir", str(R1_DIR / relative)])


def _fake_repo(tmp_path: Path) -> Path:
    """Copy the shell script and what it calls into tmp_path; return the fake evals/r1."""
    fake_r1 = tmp_path / "repo" / "evals" / "r1"
    (fake_r1 / "build_scripts").mkdir(parents=True)
    for name in ("run_judges.sh", "common.py", "judge.py"):
        shutil.copyfile(BUILD_DIR / name, fake_r1 / "build_scripts" / name)
    return fake_r1


def test_guard_matches_by_file_identity_when_the_spelling_differs(tmp_path: Path) -> None:
    fake_r1 = _fake_repo(tmp_path)
    common = _load_common(fake_r1 / "build_scripts" / "common.py")
    if os.name == "nt":
        spelled = Path("\\\\?\\" + str(fake_r1.resolve()))  # extended-length spelling
    else:
        spelled = tmp_path / "alias"
        spelled.symlink_to(fake_r1, target_is_directory=True)

    assert common.is_inside_frozen(spelled)
    assert common.is_inside_frozen(spelled / "not-yet-created")
    assert not common.is_inside_frozen(tmp_path / "work")


def _bash() -> str:
    """Return a real bash: on Windows the one shipped with Git, never the System32 WSL stub."""
    if os.name != "nt":
        found = shutil.which("bash")
        assert found, "bash not found"
        return found
    git = shutil.which("git")
    assert git, "git not found"
    for parent in Path(git).resolve().parents:
        candidate = parent / "bin" / "bash.exe"
        if candidate.is_file():
            return str(candidate)
    raise AssertionError("Git's bash.exe not found")


def _run_judges(fake_r1: Path, work: Path, python: str) -> int:
    proc = subprocess.run(
        [_bash(), (fake_r1 / "build_scripts" / "run_judges.sh").as_posix(), work.as_posix()],
        env={**os.environ, "PYTHON": python},
        capture_output=True,
        check=False,
        timeout=60,
    )
    return proc.returncode


def _files(root: Path) -> set[str]:
    return {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if "__pycache__" not in p.parts
    }


def test_run_judges_refuses_the_frozen_directory_and_writes_nothing(tmp_path: Path) -> None:
    fake_r1 = _fake_repo(tmp_path)
    spellings = [fake_r1, fake_r1 / "build_scripts"]
    upper = fake_r1.parent.parent / "EVALS" / "R1"
    if upper.is_dir():  # case-insensitive filesystem
        spellings.append(upper)
    try:
        link = tmp_path / "link"
        link.symlink_to(fake_r1, target_is_directory=True)
        spellings.append(link)
    except OSError:  # creating symlinks needs a privilege on Windows
        pass
    before = _files(fake_r1)

    for work in spellings:
        assert _run_judges(fake_r1, work, Path(sys.executable).as_posix()) != 0, work.name
        assert _files(fake_r1) == before, work.name


@pytest.mark.parametrize(
    ("failing_model", "expected_done"),
    [("none", True), ("llama3.1:8b", False), ("qwen2.5:14b", False)],
)
def test_run_judges_reports_a_failed_judge_call(
    tmp_path: Path, failing_model: str, expected_done: bool
) -> None:
    fake_r1 = _fake_repo(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    stub = tmp_path / "stub-python"
    stub.write_text(
        f'#!/bin/sh\ncase "$*" in *judge.py*{failing_model}*) exit 1 ;; esac\nexit 0\n',
        encoding="utf-8",
        newline="\n",
    )
    stub.chmod(0o755)

    status = _run_judges(fake_r1, work, stub.as_posix())

    assert (status == 0) is expected_done
    log = work / "judges.log"
    assert ("ALLDONE" in log.read_text(encoding="utf-8")) is expected_done
