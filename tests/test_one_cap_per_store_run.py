"""One hard cap per store and run (docs/ops/first-gated-rollout.md section 5.4, point 6): robots.txt,
sitemap, feed, single products, redirect hops and every sample. Hermetic: these tests count the calls
that would reach the network, not what the code reports."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
sys.path.insert(0, str(Path(__file__).parent))
import dead_link_sample as dl  # noqa: E402
import delta_fetch as df  # noqa: E402
import drop_candidate_sample as dc  # noqa: E402
import refresh_feed as rf  # noqa: E402
from test_delta_fetch import DOM, REC, Net, fetcher  # noqa: E402
from test_request_cap_hard import POSITIONS, _failing, _shop, small_pages  # noqa: E402, F401

from src.config.store_registry import STORE_REGISTRY  # noqa: E402

A, B = "theamethyststore", "jadeblue"
KINDS = ["ok", "429", "500", "redirect"]


def _shop_with_robots(kind: str, start: int, robots: str):  # noqa: ANN202
    """``_failing`` shop whose robots.txt answers directly, moves to www, or fails."""
    pages = _failing(kind, start) if kind != "ok" else _shop

    def handler(url: str) -> rf.HttpResponse:
        parts = urlsplit(url)
        if parts.path != "/robots.txt":
            return pages(url)
        if robots == "moved" and parts.hostname == DOM:
            return rf.HttpResponse(301, {"location": f"https://www.{DOM}/robots.txt"}, "")
        return rf.HttpResponse(500, {}, "") if robots == "down" else rf.HttpResponse(404, {}, "")

    return handler


@pytest.mark.parametrize("robots", ["direct", "moved", "down"])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("position", POSITIONS)
def test_the_fetch_counts_every_request_and_never_passes_the_cap(
    position: str, kind: str, robots: str
) -> None:
    for budget in range(1, 10):
        for start in range(1, budget + 1):
            net = Net(_shop_with_robots(kind, start, robots))
            row = df.fetch_store(
                fetcher(net),
                REC,
                POSITIONS[position],
                budget,
                None,
                has_base_rows=position == "sitemap first",
            )
            where = f"budget {budget}, trouble from {start}: {row['status']} {net.urls}"
            assert len(net.urls) <= budget, where
            assert row["requests"] == len(net.urls), where


def test_a_cap_used_up_by_robots_is_partial_not_a_failure() -> None:
    row = df.fetch_store(fetcher(Net(_shop_with_robots("ok", 1, "moved"))), REC, None, 1, None)
    assert row["status"] == df.PARTIAL and row["meta"] is None and "budget of 1" in row["detail"]


def test_an_alias_robots_read_that_uses_the_last_request_stops_the_redirect() -> None:
    """robots, page (301 to www), www robots: the cap of 3 leaves nothing for the www page."""
    net = Net(_shop_with_robots("redirect", 1, "direct"))
    row = df.fetch_store(fetcher(net), REC, None, 3, None)
    assert [urlsplit(u).path for u in net.urls][-1] == "/robots.txt" and len(net.urls) == 3
    assert row["status"] == df.PARTIAL


class Shop:
    """Counts what is sent per site. Product pages answer ``status`` after ``hops`` www hops."""

    def __init__(self, status: int = 404, hop: bool = False) -> None:
        self.sent: Counter[str] = Counter()
        self.robots = 0
        self.status, self.hop = status, hop

    def __call__(self, url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        parts = urlsplit(url)
        host = parts.hostname or ""
        self.sent[rf.site_key(host)] += 1
        if parts.path == "/robots.txt":
            self.robots += 1
            return rf.HttpResponse(404, {}, "")
        if self.hop and not host.startswith("www."):
            return rf.HttpResponse(301, {"location": f"https://www.{host}{parts.path}"}, "")
        return rf.HttpResponse(self.status, {}, "")


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rf.DomainThrottle, "wait", lambda self, d: None)


def _site(store: str) -> str:
    return rf.site_key(str(STORE_REGISTRY[store].domain))


def _links(store: str, n: int, start: int = 0) -> list[dict[str, str]]:
    host = rf.site_key(str(STORE_REGISTRY[store].domain))
    return [
        {"store": store, "article_id": str(i), "url": f"https://{host}/products/h{i}"}
        for i in range(start, start + n)
    ]


def _check(tmp: Path, name: str, links: list[dict[str, str]], shop: Shop, *earlier: str) -> dict:
    (tmp / "s.json").write_text(json.dumps(links), encoding="utf-8")
    args = ["check", "--sample", str(tmp / "s.json"), "--out", str(tmp / name)]
    args += ["--fetch-summary", str(tmp / "fetch.json")]
    for e in earlier:
        args += ["--earlier", str(tmp / e)]
    assert dl.main(args, get=shop) == 0
    return json.loads((tmp / name).read_text(encoding="utf-8"))


def _fetch(tmp: Path, *stores: tuple[str, int, int]) -> dict:
    rows = [{"slug": s, "budget": b, "requests": used} for s, b, used in stores]
    out = {"stores": rows, "requests_per_store": 60}
    (tmp / "fetch.json").write_text(json.dumps(out), encoding="utf-8")
    return out


@pytest.mark.parametrize("hop", [False, True], ids=["direct", "redirecting"])
@pytest.mark.parametrize("used", [0, 20, 33, 39, 40, 41])
def test_all_samples_together_stay_inside_what_the_fetch_left(
    tmp_path: Path, used: int, hop: bool
) -> None:
    fetch = _fetch(tmp_path, (A, 40, used), (B, 40, 38))
    shop = Shop(hop=hop)
    one = _check(tmp_path, "1.json", _links(A, 10) + _links(B, 5), shop)
    two = _check(tmp_path, "2.json", _links(A, 10, 10), shop, "1.json")
    left = dl.requests_left(fetch, [one, two], {})
    three = dc.run(_links(A, 15, 20), left, shop)
    assert shop.sent[_site(A)] <= max(40 - used, 0)
    assert shop.sent[_site(B)] <= 2
    counted = sum(
        r["requests"] for rep in (one, two, three) for r in rep["rows"] if r["store"] == A
    )
    assert counted == shop.sent[_site(A)]  # robots.txt included: the next sample sees all of it
    if used == 20:
        assert shop.sent[_site(A)] == 20  # and what is left is really used


def test_a_link_that_does_not_fit_is_open_not_dead(tmp_path: Path) -> None:
    _fetch(tmp_path, (A, 40, 37))
    rep = _check(tmp_path, "1.json", _links(A, 4), Shop())
    assert [r["status"] for r in rep["rows"]] == ["404", "404", dl.BUDGET_USED, dl.BUDGET_USED]
    assert [r["requests"] for r in rep["rows"]] == [2, 1, 0, 0]  # the first one read robots.txt
    assert len(rep["dead"]) == 2


def test_a_robots_read_that_does_not_fit_is_not_sent_and_says_nothing(tmp_path: Path) -> None:
    _fetch(tmp_path, (A, 40, 40))
    shop = Shop()
    rep = _check(tmp_path, "1.json", _links(A, 2), shop)
    assert not shop.sent and rep["status_counts"] == {dl.BUDGET_USED: 2}


def test_a_store_the_fetch_did_not_visit_still_has_a_cap(tmp_path: Path) -> None:
    _fetch(tmp_path, (B, 40, 0))
    shop = Shop(hop=True)
    _check(tmp_path, "1.json", _links(A, 40), shop)
    assert shop.sent[_site(A)] == dl.UNFETCHED_CAP == 40


def test_two_samples_of_an_unvisited_store_share_its_cap(tmp_path: Path) -> None:
    _fetch(tmp_path, (B, 40, 0))
    shop = Shop(hop=True)
    _check(tmp_path, "1.json", _links(A, 15), shop)
    _check(tmp_path, "2.json", _links(A, 25), shop, "1.json")
    assert shop.sent[_site(A)] == dl.UNFETCHED_CAP


def test_an_earlier_sample_without_request_counts_is_refused(tmp_path: Path) -> None:
    _fetch(tmp_path, (A, 40, 0))
    (tmp_path / "old.json").write_text(
        json.dumps({"rows": [{"store": A, "status": "200"}]}), encoding="utf-8"
    )
    shop = Shop()
    with pytest.raises(KeyError):
        _check(tmp_path, "1.json", _links(A, 1), shop, "old.json")
    assert not shop.sent


def test_an_unvisited_store_never_gets_more_than_the_runs_own_limit(tmp_path: Path) -> None:
    """A dispatch with a small ``requests_per_store`` binds the samples of every store."""
    fetch = tmp_path / "fetch.json"
    fetch.write_text(json.dumps({"requests_per_store": 4, "stores": []}), encoding="utf-8")
    shop = Shop()
    _check(tmp_path, "one", _links(A, 10), shop)
    assert shop.sent.total() == 4
    _check(tmp_path, "two", _links(A, 10, 10), shop, "one")  # known from the first sample only
    assert shop.sent.total() == 4


def test_the_cap_ending_inside_a_robots_redirect_is_not_a_refusal_by_the_store() -> None:
    """robots.txt, page (301 to www), www robots.txt (301 to bare): the cap of 3 ends there."""

    def handler(url: str) -> rf.HttpResponse:
        parts = urlsplit(url)
        if parts.path == "/robots.txt" and parts.hostname == DOM:
            return rf.HttpResponse(404, {}, "")
        host = DOM if parts.path == "/robots.txt" else f"www.{DOM}"
        return rf.HttpResponse(301, {"location": f"https://{host}{parts.path}"}, "")

    net = Net(handler)
    row = df.fetch_store(fetcher(net), REC, None, 3, None)
    assert len(net.urls) == 3 and row["status"] == df.PARTIAL and "budget of 3" in row["detail"]
