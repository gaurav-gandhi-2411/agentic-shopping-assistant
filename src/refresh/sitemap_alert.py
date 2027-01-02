"""Render the prod-alert issue for stores whose sitemap drop was REFUSED (large-drop rule).

Input: the build report's ``sitemap_alerts`` (src/refresh/incremental.py ``alert_entry``). Pure
text: no network and no ``gh`` call, so it is testable offline.

    python -X utf8 -m src.refresh.sitemap_alert --report out/report.json --out issue.json

writes ``{"title": ..., "body": ...}`` (nothing when there are no alerts, exit 0). Run it without
``-I``: isolated mode drops the working directory, so ``-m src....`` cannot import.

    python -X utf8 -m src.refresh.sitemap_alert --evidence drop-evidence.json --out evidence-issue.json

does the same, under its own title, for saved drop evidence that could not be read (opened by the
evidence-alert job, on every master run).

The refused-drop issue itself is opened by ``.github/workflows/catalogue-refresh.yml`` (alert job, publish runs
only) through ``scripts/ops/refresh_alert.py --issue-json issue.json``, which reuses the V3c prod-alert
lifecycle and refuses any title other than the two here: one stable title, so one open issue is updated,
never duplicated.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.refresh import drop_rule

TITLE = "prod-alert: catalogue refresh refused the sitemap drop"
RESTART_TITLE = "prod-alert: catalogue refresh could not read its drop evidence"
REASONS = {
    "sitemap_not_complete": "the sitemap read was not flagged complete",
    "sitemap_child_failed": "a child sitemap was not fetched, not HTTP 200 or did not parse",
    "sitemap_empty": "the sitemap lists no products",
    "no_sitemap": "no sitemap was read",
    "store_stopped": "the store stopped answering before its sitemap could be used",
    "shrink_guard": "fewer than half of the rows would remain (sold out or filtered), so none changed",
    "not_corroborated": "many rows would drop and the evidence does not yet allow all of them (evidence "
    "`feed_not_read`: the feed is still being read; `mixed`: every row is checked on its own)",
}


def _children(children: list[dict[str, Any]]) -> str:
    if not children:
        return "no child evidence"
    bad = [
        c
        for c in children
        if c.get("verdict") == "ok" and not (c.get("status") == 200 and c.get("parsed"))
    ]
    total = sum(1 for c in children if c.get("verdict") == "ok")
    if not bad:
        return f"{total}/{total} product children 200"
    shown = ", ".join(f"{c.get('path')} -> {c.get('status')}" for c in bad[:5])
    return f"{total - len(bad)}/{total} product children 200; failing: {shown}" + (
        f" (+{len(bad) - 5} more)" if len(bad) > 5 else ""
    )


def render_alert_issue(alerts: list[dict[str, Any]], run_url: str = "") -> tuple[str, str] | None:
    """``(title, markdown body)`` for the refusals, or None when there are none.

    The title is constant so a workflow can find and update one open issue. Every row carries the
    numbers: listed, previous known (and whether it is the seeded served count), ratio, floor, and
    the child sitemap statuses.
    """
    if not alerts:
        return None
    lines = [
        f"{len(alerts)} store(s) kept their rows because the sitemap drop was refused "
        "(docs/ops/first-gated-rollout.md, section 5.4: drop only from a complete sitemap; when many "
        "rows would go, only after a sample of them was dead).",
        "",
    ]
    if run_url:
        lines += [f"Run: {run_url}", ""]
    lines += [
        "| store | reason | listed | previous known | source | ratio | candidates | evidence | children |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for a in sorted(alerts, key=lambda x: x["slug"]):
        ratio = "n/a" if a.get("ratio") is None else f"{a['ratio']:.3f}"
        lines.append(
            f"| {a['slug']} | {a['reason']} | {a['listed']} | {a['previous_known']} | "
            f"{a.get('previous_known_source', 'state')} | {ratio} | {a.get('candidates', 0)} | "
            f"{a.get('corroboration') or 'n/a'} | {_children(a.get('children') or [])} |"
        )
    lines += ["", "Reasons:"]
    lines += [f"- `{k}`: {v}" for k, v in REASONS.items() if any(a["reason"] == k for a in alerts)]
    return TITLE, "\n".join(lines) + "\n"


def render_restart_issue(restarted: list[str], run_url: str = "") -> tuple[str, str] | None:
    """``(title, markdown body)`` for the stores whose saved evidence could not be read, or None."""
    if not restarted:
        return None
    body = (
        f"The saved evidence for large drops could not be read: {', '.join(restarted)}. It is being collected "
        "again. Until then, stores that need it keep their rows.\n"
    )
    return RESTART_TITLE, body + (f"\nRun: {run_url}\n" if run_url else "")


def main(argv: list[str] | None = None) -> int:
    """CLI: report.json -> issue.json (``title``, ``body``); writes nothing without alerts."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--report", type=Path)
    what.add_argument("--evidence", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--run-url", default="")
    a = ap.parse_args(argv)
    if a.evidence:
        rendered = render_restart_issue(drop_rule.restarted_in(a.evidence), a.run_url)
    else:
        report = json.loads(a.report.read_text(encoding="utf-8"))
        rendered = render_alert_issue(report.get("sitemap_alerts") or [], a.run_url)
    if rendered is None:
        return 0
    a.out.write_text(json.dumps({"title": rendered[0], "body": rendered[1]}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
