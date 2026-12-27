"""scripts/ops/dead_link_sample.py: polite per-domain check and the seeded sample. Hermetic."""

from __future__ import annotations

import json
import sys
import urllib.robotparser
from pathlib import Path

import pandas as pd
import pytest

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


def test_carried_only_samples_just_the_rows_kept_from_the_served_index(tmp_path: Path) -> None:
    """Carried = still carrying the seed sentinel hash (never refetched), not merely unchanged."""
    from src.refresh import state as st

    a, b = sorted(public_stores() & refreshable_stores())[:2]
    seed = st.SEED_CONTENT_HASH
    rows = [(a, 1, seed), (a, 2, "real"), (a, 5, "real"), (b, 3, seed), (b, 4, seed)]
    _state(tmp_path / "new.npz", rows)
    # prev_state equal to the new state makes EVERY row "carried_over" by the old definition
    new = tmp_path / "new.npz"
    out = dl.make_sample_from_state(new, new, n=40, carried_only=True)
    assert {r["article_id"] for r in out} == {"1", "3", "4"}
    assert all(r["carried_over"] for r in out)
    assert {r["store"] for r in out[:2]} == {a, b}  # one per store first
    assert out == dl.make_sample_from_state(tmp_path / "new.npz", None, n=40, carried_only=True)
    everything = dl.make_sample_from_state(tmp_path / "new.npz", None, n=40)
    assert {r["article_id"] for r in everything} == {"1", "2", "3", "4", "5"}  # default unchanged


def test_carried_only_with_no_seed_rows_is_empty_and_the_cli_does_not_fail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = sorted(public_stores() & refreshable_stores())[0]
    _state(tmp_path / "new.npz", [(a, 1, "real"), (a, 2, "real")])
    assert dl.make_sample_from_state(tmp_path / "new.npz", n=40, carried_only=True) == []
    out = tmp_path / "s.json"
    state = str(tmp_path / "new.npz")
    rc = dl.main(["make-from-state", "--state", state, "--carried-only", "--out", str(out)])
    assert rc == 0 and json.loads(out.read_text(encoding="utf-8")) == []
    assert "no carried-over rows" in capsys.readouterr().out
    # checking an empty sample is a no-op, not a failure
    rep = tmp_path / "r.json"
    assert dl.main(["check", "--sample", str(out), "--out", str(rep)]) == 0
    assert json.loads(rep.read_text(encoding="utf-8"))["n"] == 0


def test_check_reports_carried_over_split() -> None:
    sample = [
        {"store": "a", "article_id": "1", "url": "https://a.example/products/x", "carried_over": True},
        {"store": "a", "article_id": "2", "url": "https://a.example/products/y", "carried_over": False},
    ]

    def get(url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        return rf.HttpResponse(404 if url.endswith("/x") else 200, {}, "ok")

    out = dl.check(sample, get, _throttle())
    assert out["carried_over_sampled"] == 1 and out["status_counts_carried_over"] == {"404": 1}


def _timed_throttle() -> tuple[rf.DomainThrottle, list[float]]:
    """A throttle on a fake clock; the list is the clock, so a get() can stamp its call time."""
    clock = [0.0]

    def sleep(s: float) -> None:
        clock[0] += s

    return rf.DomainThrottle(clock=lambda: clock[0], sleep=sleep), clock


def _two_pages(
    robots_body: str,
) -> tuple[list[dict[str, str]], list[tuple[str, float]], rf.DomainThrottle, rf.HttpGet]:
    sample = [
        {"store": "a", "article_id": str(i), "url": f"https://a.example/products/p{i}"}
        for i in (1, 2)
    ]
    th, clock = _timed_throttle()
    calls: list[tuple[str, float]] = []

    def get(url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        calls.append((url, clock[0]))
        if url.endswith("/robots.txt"):
            return rf.HttpResponse(200, {}, robots_body)
        return rf.HttpResponse(200, {}, "ok")

    return sample, calls, th, get


def test_check_honours_a_robots_crawl_delay_for_the_project_token() -> None:
    # final review of #172 (LOW-1): check never applied Crawl-delay
    sample, calls, th, get = _two_pages(f"User-agent: {rf.ROBOTS_TOKEN}\nCrawl-delay: 7\n")
    out = dl.check(sample, get, th)
    assert out["per_store"]["a"] == {"200": 2}
    pages = [t for u, t in calls if "/products/" in u]
    assert pages[1] - pages[0] >= 7.0  # the 1 s floor raised to the delay


def test_check_keeps_the_one_second_floor_without_a_crawl_delay() -> None:
    sample, calls, th, get = _two_pages("User-agent: *\nDisallow: /nope\n")
    dl.check(sample, get, th)
    pages = [t for u, t in calls if "/products/" in u]
    assert 1.0 <= pages[1] - pages[0] < 2.0


def test_check_refuses_a_crawl_delay_above_the_cap_and_accepts_the_cap() -> None:
    cap = int(rf.MAX_CRAWL_DELAY_S)
    sample, calls, th, get = _two_pages(f"User-agent: *\nCrawl-delay: {cap + 1}\n")
    out = dl.check(sample, get, th)
    assert out["per_store"]["a"] == {"robots_disallow": 2}
    assert [u for u, _ in calls] == ["https://a.example/robots.txt"]  # no product page fetched
    sample, calls, th, get = _two_pages(f"User-agent: *\nCrawl-delay: {cap}\n")
    assert dl.check(sample, get, th)["per_store"]["a"] == {"200": 2}


def test_check_applies_the_slow_store_gap_floor() -> None:
    sample, calls, th, get = _two_pages("")
    dl.check(sample, get, th, min_gaps={"a.example": 3.0})
    pages = [t for u, t in calls if "/products/" in u]
    assert pages[1] - pages[0] >= 3.0


def test_slow_store_gaps_cover_the_thirteen_slow_stores_at_three_seconds() -> None:
    gaps = dl.slow_store_gaps()
    assert len(gaps) == 13 and set(gaps.values()) == {3.0}
    assert gaps[STORE_REGISTRY["mohanlalsons"].domain] == 3.0


def test_fourth_redirect_hop_costs_no_robots_rule_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """final review of #172 (LOW-2): the hop count is checked before the target's robots.txt.

    Only two hosts qualify (bare and www), both already read by hop 1, so the extra cost was a
    robots rule evaluation (and, for an unread host, a request), not a new fetch; the spy sees it.
    """
    consulted: list[str] = []
    real = dl.urllib.robotparser.RobotFileParser.can_fetch

    def spy(self: urllib.robotparser.RobotFileParser, agent: str, url: str) -> bool:
        consulted.append(url)
        return real(self, agent, url)

    monkeypatch.setattr(dl.urllib.robotparser.RobotFileParser, "can_fetch", spy)
    hosts = ["a.example", "www.a.example"]
    seen: list[str] = []

    def get(url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        seen.append(url)
        if url.endswith("/robots.txt"):
            return rf.HttpResponse(200, {}, "User-agent: *\nDisallow:\n")
        n = sum("/products/" in u for u in seen)  # 1-based product request number
        return rf.HttpResponse(301, {"location": f"https://{hosts[n % 2]}/products/h{n}"}, "")

    sample = [{"store": "a", "article_id": "1", "url": "https://a.example/products/p"}]
    out = dl.check(sample, get, _throttle())
    assert out["per_store"]["a"] == {"redirect_refused": 1}
    assert sum("/products/" in u for u in seen) == rf.MAX_REDIRECTS + 1  # 1 + 3 allowed hops
    # rules consulted for the start URL and hops 1-3 only, never for the 4th target
    assert consulted == [
        "https://a.example/products/p",
        "https://www.a.example/products/h1",
        "https://a.example/products/h2",
        "https://www.a.example/products/h3",
    ]
