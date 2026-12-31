"""What the R1 study scripts share: the work folder, and which answers may be judged and counted."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def work_dir(path: Path) -> Path:
    """The folder for transcripts and verdicts. Refuses one inside any git repository: they are not committed."""
    path = path.resolve()
    if any((p / ".git").exists() for p in (path, *path.parents)):
        raise SystemExit(f"{path} must be outside every repository: transcripts are not committed")
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_lines(path: Path) -> list[dict[str, Any]]:
    """The rows of a JSONL file; none when there is no file."""
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text("utf-8").splitlines()]


def append(path: Path, row: dict[str, Any]) -> None:
    """Add one row to a JSONL file."""
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_checks(work: Path) -> dict[str, dict[str, Any]]:
    """What the live logs said about each answer (``run_dev.check_rows``)."""
    path = work / "checks.json"
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def usable(work: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """(answers that gpt-oss-20b gave, ids of the others). Refuses when an answer was never checked."""
    rows, checks = read_lines(work / "transcripts.jsonl"), read_checks(work)
    missing = [r["id"] for r in rows if r["id"] not in checks]
    if missing:
        raise SystemExit(f"not checked against the live logs (run_dev.py --check): {', '.join(missing)}")
    return [r for r in rows if checks[r["id"]]["clean"]], [r["id"] for r in rows if not checks[r["id"]]["clean"]]
