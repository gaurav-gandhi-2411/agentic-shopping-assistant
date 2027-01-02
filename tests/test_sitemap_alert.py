"""src/refresh/sitemap_alert.py: the prod-alert issue text for refused sitemap drops, and the
fetch-row -> FeedStore wiring of the child-sitemap evidence. Offline, tmp_path only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import incremental_build as ib  # noqa: E402

from src.refresh import drop_rule  # noqa: E402
from src.refresh import sitemap_alert as sa  # noqa: E402

KIDS = [
    {
        "path": "/sitemap_products_1.xml",
        "verdict": "ok",
        "status": 200,
        "parsed": True,
        "handles": 9,
    },
    {
        "path": "/sitemap_products_2.xml",
        "verdict": "ok",
        "status": 503,
        "parsed": False,
        "handles": 0,
    },
    {
        "path": "/sitemap_pages_1.xml",
        "verdict": "not_product",
        "status": None,
        "parsed": False,
        "handles": 0,
    },
]
ALERT = {
    "slug": "mohanlalsons",
    "reason": "sitemap_child_failed",
    "listed": 2257,
    "previous_known": 1733,
    "previous_known_source": "seeded_served",
    "ratio": 1.3024,
    "floor_percent": 80,
    "children": KIDS,
}


def test_no_alerts_renders_nothing() -> None:
    assert sa.render_alert_issue([]) is None


def test_issue_carries_every_number_and_the_failing_children() -> None:
    title, body = sa.render_alert_issue(
        [
            ALERT,
            {
                **ALERT,
                "slug": "libas",
                "reason": "not_corroborated",
                "listed": 300,
                "ratio": 0.173,
                "children": [],
            },
        ],
        run_url="https://example.invalid/run/1",
    )
    assert title == sa.TITLE and "https://example.invalid/run/1" in body
    row = next(line for line in body.splitlines() if line.startswith("| mohanlalsons"))
    for part in (
        "sitemap_child_failed",
        "2257",
        "1733",
        "seeded_served",
        "1.302",
        "1/2 product children 200",
        "/sitemap_products_2.xml -> 503",
    ):
        assert part in row
    assert "| libas | not_corroborated | 300 |" in body and "no child evidence" in body
    assert "`not_corroborated`" in body and "`sitemap_child_failed`" in body
    assert body.index("| libas") < body.index("| mohanlalsons")  # sorted by store


def test_the_title_is_stable_so_one_issue_is_updated_not_duplicated() -> None:
    assert sa.render_alert_issue([ALERT])[0] == sa.render_alert_issue([{**ALERT, "listed": 1}])[0]


def test_cli_writes_issue_json_only_when_there_are_alerts(tmp_path: Path) -> None:
    rep = tmp_path / "report.json"
    out = tmp_path / "issue.json"
    rep.write_text(json.dumps({"sitemap_alerts": []}), encoding="utf-8")
    assert sa.main(["--report", str(rep), "--out", str(out)]) == 0 and not out.exists()
    rep.write_text(json.dumps({"sitemap_alerts": [ALERT]}), encoding="utf-8")
    assert sa.main(["--report", str(rep), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["title"] == sa.TITLE


def test_load_feeds_hands_the_child_evidence_to_the_builder(tmp_path: Path) -> None:
    meta = {"crawl": "complete", "next_page": 1, "handles": {}}
    summary = {
        "stores": [
            {"slug": "a", "status": "partial", "meta": meta, "sitemap_children": KIDS},
            {"slug": "b", "status": "http_error", "sitemap_children": KIDS},
            {"slug": "c", "status": "partial", "meta": meta},
        ]
    }
    feeds = {f.slug: f for f in ib.load_feeds(summary, tmp_path)}
    assert feeds["a"].sitemap_children == KIDS and feeds["b"].sitemap_children == KIDS
    assert feeds["c"].sitemap_children is None  # an old summary: no evidence, so no drop


def test_restarted_evidence_is_an_alert_of_its_own(tmp_path: Path) -> None:
    ev, out = tmp_path / "drop-evidence.json", tmp_path / "issue.json"
    drop_rule.write_evidence({}, ev, ["libas", "tjori"])
    assert sa.main(["--evidence", str(ev), "--out", str(out), "--run-url", "https://run"]) == 0
    issue = json.loads(out.read_text(encoding="utf-8"))
    assert issue["title"] == sa.RESTART_TITLE != sa.TITLE
    assert all(x in issue["body"] for x in ("could not be read", "libas, tjori", "https://run"))


def test_healthy_evidence_opens_no_issue(tmp_path: Path) -> None:
    drop_rule.write_evidence({}, tmp_path / "e.json")
    assert sa.main(["--evidence", str(tmp_path / "e.json"), "--out", str(tmp_path / "issue.json")]) == 0
    assert not (tmp_path / "issue.json").exists()
