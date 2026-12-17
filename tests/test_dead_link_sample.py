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


def test_check_skips_a_domain_whose_robots_is_unreadable() -> None:
    # final review of #172 (LOW): 401/403/5xx on robots.txt used to read as "nothing disallowed"
    sample = [
        {"store": s, "article_id": s, "url": f"https://{s}.example/products/p"}
        for s in ("forbidden", "broken", "missing")
    ]
    seen: list[str] = []

    def get(url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        seen.append(url)
        if url == "https://forbidden.example/robots.txt":
            return rf.HttpResponse(403, {}, "")
        if url == "https://broken.example/robots.txt":
            return rf.HttpResponse(503, {}, "")
        if url.endswith("/robots.txt"):
            return rf.HttpResponse(404, {}, "")  # no robots file: no rules
        return rf.HttpResponse(200, {}, "ok")

    out = dl.check(sample, get, _throttle())
    assert out["per_store"] == {
        "broken": {"robots_unreadable": 1},
        "forbidden": {"robots_unreadable": 1},
        "missing": {"200": 1},
    }
    assert "https://forbidden.example/products/p" not in seen
    assert "https://broken.example/products/p" not in seen


def test_make_sample_is_seeded_capped_and_one_per_store_first(tmp_path: Path) -> None:
    slugs = sorted(public_stores() & refreshable_stores())[:5]
    rows = [{"article_id": f"{s}{i}", "pdp_handle": f"h{i}", "store": s} for s in slugs for i in range(6)]
    p = tmp_path / "c.parquet"
    pd.DataFrame(rows).to_parquet(p)
    first = dl.make_sample(p, n=8)
    assert first == dl.make_sample(p, n=8)  # deterministic
    assert len(first) == 8 and {r["store"] for r in first[:5]} == set(slugs)
    assert all(r["url"] == f"https://{STORE_REGISTRY[r['store']].domain}/products/{r['article_id'][len(r['store']):] and 'h' + r['article_id'][len(r['store']):]}" for r in first)


def _state(path: Path, rows: list[tuple[str, int, str]]) -> None:
    import numpy as np

    from src.refresh import state as st

    z = lambda d: np.zeros(d, np.float32)  # noqa: E731 - vectors are irrelevant here
    out = [
        st.StateRow(s, str(n), h, {"article_id": str(n), "pdp_handle": f"h{n}"}, z(st.TEXT_DIM), z(st.CLIP_DIM))
        for s, n, h in rows
    ]
    st.write_state(st.IndexState(out, {}, "t", {}), path)


def test_sample_from_state_covers_carried_over_rows_and_flags_them(tmp_path: Path) -> None:
    """The would-be index is sampled, one per store first; a row unchanged since the previous
    state is flagged carried_over, a new or changed one is not."""
    a, b = sorted(public_stores() & refreshable_stores())[:2]
    prev = [(a, 1, "x"), (a, 2, "x"), (b, 3, "x")]
    new = [(a, 1, "x"), (a, 2, "CHANGED"), (b, 3, "x"), (b, 4, "y")]
    _state(tmp_path / "prev.npz", prev)
    _state(tmp_path / "new.npz", new)
    out = dl.make_sample_from_state(tmp_path / "new.npz", tmp_path / "prev.npz", n=4)
    assert out == dl.make_sample_from_state(tmp_path / "new.npz", tmp_path / "prev.npz", n=4)
    assert len(out) == 4 and {r["store"] for r in out[:2]} == {a, b}
    flags = {r["article_id"]: r["carried_over"] for r in out}
    assert flags == {"1": True, "2": False, "3": True, "4": False}
    assert out[0]["url"].startswith(f"https://{STORE_REGISTRY[out[0]['store']].domain}/products/h")
    nopref = dl.make_sample_from_state(tmp_path / "new.npz", None, n=4)
    assert not any(r["carried_over"] for r in nopref)


def test_check_reports_carried_over_split() -> None:
    sample = [
        {"store": "a", "article_id": "1", "url": "https://a.example/products/x", "carried_over": True},
        {"store": "a", "article_id": "2", "url": "https://a.example/products/y", "carried_over": False},
    ]

    def get(url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        return rf.HttpResponse(404 if url.endswith("/x") else 200, {}, "ok")

    out = dl.check(sample, get, _throttle())
    assert out["carried_over_sampled"] == 1 and out["status_counts_carried_over"] == {"404": 1}
