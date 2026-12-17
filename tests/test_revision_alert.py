"""Revision-count alert: threshold boundary, fail-closed parsing, issue lifecycle. Hermetic (no gh)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import revision_alert as ra  # noqa: E402


def listing(n: int) -> str:
    return json.dumps([{"metadata": {"name": f"r-{i:04d}"}} for i in range(n)])


@pytest.mark.parametrize(("n", "alert"), [(1, False), (499, False), (500, False), (501, True)])
def test_threshold_boundary_is_strictly_above_500(n: int, alert: bool) -> None:
    assert ra.count_revisions(listing(n)) == n
    assert ra.over_threshold(ra.count_revisions(listing(n))) is alert


@pytest.mark.parametrize("text", ["", "   ", "{broken", "null", "{}", '"x"', "[]", "[1, 2]"])
def test_empty_or_garbled_output_raises_never_zero(text: str) -> None:
    with pytest.raises(ra.RevisionCountError):
        ra.count_revisions(text)


class FakeGh:
    """Records gh calls; ``open_titles`` is what `issue list` returns."""

    def __init__(self, open_titles: list[str]) -> None:
        self.open_titles = open_titles
        self.calls: list[list[str]] = []

    def __call__(self, args: list[str], stdin: str | None) -> str:
        self.calls.append(args)
        if args[:2] == ["issue", "list"]:
            return "\n".join(f"{i + 7}\t{t}" for i, t in enumerate(self.open_titles))
        if args[:2] == ["label", "list"]:
            return "prod-alert"
        return ""


REAL_APPLY = ra.refresh_alert.apply


def _run(tmp_path: Path, text: str, gh: FakeGh, monkeypatch: pytest.MonkeyPatch) -> int:
    f = tmp_path / "revs.json"
    f.write_text(text, encoding="utf-8")

    def apply(*a: object, **kw: object) -> object:
        return REAL_APPLY(*a, runner=gh, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(ra.refresh_alert, "apply", apply)
    return ra.main(["--repo", "o/r", "--run-url", "https://x/run/1", "--revisions-json", str(f)])


def test_501_opens_the_issue_and_500_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = FakeGh([])
    assert _run(tmp_path, listing(501), gh, monkeypatch) == 0
    assert any(c[:2] == ["issue", "create"] for c in gh.calls)
    gh = FakeGh([])
    assert _run(tmp_path, listing(500), gh, monkeypatch) == 0
    assert not any(c[:2] == ["issue", "create"] for c in gh.calls)


def test_open_issue_is_updated_then_closed_when_back_under(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = FakeGh([ra.ALERT_TITLE])
    assert _run(tmp_path, listing(600), gh, monkeypatch) == 0
    assert any(c[:2] == ["issue", "comment"] for c in gh.calls)
    gh = FakeGh([ra.ALERT_TITLE])
    assert _run(tmp_path, listing(10), gh, monkeypatch) == 0
    assert any(c[:2] == ["issue", "close"] for c in gh.calls)


def test_garbled_listing_exits_2_and_touches_no_issue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = FakeGh([ra.ALERT_TITLE])
    assert _run(tmp_path, "not json", gh, monkeypatch) == 2
    assert _run(tmp_path, "[]", gh, monkeypatch) == 2
    assert gh.calls == []  # an unreadable listing must not close an open alert either
