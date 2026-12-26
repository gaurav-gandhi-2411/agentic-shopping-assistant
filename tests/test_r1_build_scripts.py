"""Offline checks for the R1 build scripts in evals/r1/build_scripts/.

Assertions compare hashes and booleans only, so query text (including the held-out set) is never
printed in test output.
"""

from __future__ import annotations

import hashlib
import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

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


@pytest.mark.parametrize("relative", ["", "build_scripts", "build_scripts/out"])
def test_parse_cli_refuses_work_dir_inside_frozen_directory(relative: str) -> None:
    spec = importlib.util.spec_from_file_location("r1_build_common", BUILD_DIR / "common.py")
    assert spec is not None and spec.loader is not None
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)

    with pytest.raises(SystemExit):
        common.parse_cli("test", ["--work-dir", str(R1_DIR / relative)])
