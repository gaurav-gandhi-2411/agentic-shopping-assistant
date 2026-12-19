"""The two files CI's mypy ratchet flagged stay type-clean (no baseline entry, no blanket ignore).

Skipped when mypy or faiss is not importable: the faiss stubs are what make the old ``get_xb`` call and
the ndarray-into-hash call errors, so without them the check proves nothing.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = ("scripts/ops/seed_state_from_served.py", "src/refresh/state.py")


@pytest.mark.skipif(
    importlib.util.find_spec("mypy") is None or importlib.util.find_spec("faiss") is None,
    reason="needs mypy and faiss",
)
def test_state_and_seed_modules_have_no_mypy_errors() -> None:
    done = subprocess.run(  # noqa: S603 - fixed argv, repo files only
        [sys.executable, "-m", "mypy", "--no-color-output", *FILES],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    errors = [ln for ln in done.stdout.splitlines() if "error:" in ln and any(f.split("/")[-1] in ln for f in FILES)]
    assert not errors, "\n".join(errors)
