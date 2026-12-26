"""Architect decision 4: the fetch report splits "requests saved" by page-mode reason.

The total alone mixed the lastmod_unusable and backlog rules (dry run #4: 61,827 total while the
backlog rule's own saving was 1,202). Hermetic: synthetic store rows, no network.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import delta_fetch as df  # noqa: E402


def _row(slug: str, reason: str | None, saved: int | None) -> dict[str, Any]:
    row: dict[str, Any] = {
        "slug": slug, "status": "ok", "mode": "delta", "pages": 0, "requests": 0, "items": 0,
        "http_429": 0, "seconds": 0.0,
    }
    if reason:
        row["page_mode_reason"] = reason
    if saved is not None:
        row["est_requests_saved"] = saved
    return row


ROWS = [
    _row("a", "lastmod_unusable", 60_000),
    _row("b", "lastmod_unusable", 625),
    _row("c", "backlog", 1_202),
    _row("d", "backlog", -3),  # estimates are signed
    _row("e", "resuming", None),  # a resumed pass has no estimate
    _row("f", None, None),  # not in page mode
]


def test_saved_by_reason_sums_per_reason_and_keeps_zero_reasons() -> None:
    assert df.saved_by_reason(ROWS) == {
        "lastmod_unusable": 60_625,
        "backlog": 1_199,
        "resuming": 0,
    }
    assert df.saved_by_reason([_row("f", None, None)]) == {}
    assert df.saved_by_reason([_row("e", "resuming", None)]) == {"resuming": 0}


def test_markdown_reports_the_split_not_a_bare_total() -> None:
    md = df.to_markdown({"stores": ROWS})
    assert "by reason" in md
    assert "lastmod_unusable=60625" in md and "backlog=1199" in md and "resuming=0" in md


def test_total_is_the_sum_of_the_by_reason_values() -> None:
    by_reason = df.saved_by_reason(ROWS)
    assert sum(by_reason.values()) == sum(r.get("est_requests_saved", 0) for r in ROWS)
