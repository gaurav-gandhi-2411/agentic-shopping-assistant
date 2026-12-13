"""scripts/ops/dead_link_sample.py: polite per-domain check and the seeded sample. Hermetic."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import dead_link_sample as dl  # noqa: E402
import refresh_feed as rf  # noqa: E402

from src.config.store_registry import (  # noqa: E402
    STORE_REGISTRY,
    public_stores,
    refreshable_stores,
)


def _throttle() -> rf.DomainThrottle:
    clock = [0.0]

    def sleep(s: float) -> None:
        clock[0] += s

    return rf.DomainThrottle(clock=lambda: clock[0], sleep=sleep)


def test_check_counts_statuses_stops_a_domain_on_429_and_honours_robots() -> None:
    a, b = "https://a.example", "https://b.example"
    sample = [
        {"store": "a", "article_id": "1", "url": f"{a}/products/x"},
        {"store": "a", "article_id": "2", "url": f"{a}/products/gone"},
        {"store": "b", "article_id": "3", "url": f"{b}/products/y"},
        {"store": "b", "article_id": "4", "url": f"{b}/products/z"},
        {"store": "a", "article_id": "5", "url": f"{a}/products/blocked"},
    ]
    seen: list[str] = []

    def get(url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        seen.append(url)
        if url == f"{a}/robots.txt":
            return rf.HttpResponse(200, {}, "User-agent: *\nDisallow: /products/blocked\n")
        if url.endswith("/robots.txt"):
            return rf.HttpResponse(404, {}, "")
        if url.endswith("/gone"):
            return rf.HttpResponse(404, {}, "")
        if url == f"{b}/products/y":
            return rf.HttpResponse(429, {}, "")
        return rf.HttpResponse(200, {}, "ok")

    out = dl.check(sample, get, _throttle())
    assert out["per_store"]["a"] == {"200": 1, "404": 1, "robots_disallow": 1}
    assert out["per_store"]["b"] == {"429": 1, "skipped_after_429": 1}
    assert f"{b}/products/z" not in seen  # no re-probe after the 429
    assert f"{a}/products/blocked" not in seen
    assert [d["article_id"] for d in out["dead"]] == ["2"]


def test_make_sample_is_seeded_capped_and_one_per_store_first(tmp_path: Path) -> None:
    slugs = sorted(public_stores() & refreshable_stores())[:5]
    rows = [{"article_id": f"{s}{i}", "pdp_handle": f"h{i}", "store": s} for s in slugs for i in range(6)]
    p = tmp_path / "c.parquet"
    pd.DataFrame(rows).to_parquet(p)
    first = dl.make_sample(p, n=8)
    assert first == dl.make_sample(p, n=8)  # deterministic
    assert len(first) == 8 and {r["store"] for r in first[:5]} == set(slugs)
    assert all(r["url"] == f"https://{STORE_REGISTRY[r['store']].domain}/products/{r['article_id'][len(r['store']):] and 'h' + r['article_id'][len(r['store']):]}" for r in first)
