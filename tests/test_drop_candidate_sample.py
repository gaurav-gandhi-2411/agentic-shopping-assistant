"""scripts/ops/drop_candidate_sample.py: rows the sitemap no longer lists, sampled inside each store's
request budget. Hermetic: fake HTTP and a fake clock."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "ops"))
import drop_candidate_sample as dc  # noqa: E402
import refresh_feed as rf  # noqa: E402

from src.config.store_registry import STORE_REGISTRY  # noqa: E402
from src.refresh import state as st  # noqa: E402

A, B = "theamethyststore", "jadeblue"


class Shop:
    """Every ``gone`` handle answers 404, the rest 200; records the product requests."""

    def __init__(self, status: int = 404, location: str = "") -> None:
        self.status, self.location, self.urls = status, location, []

    def __call__(self, url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return rf.HttpResponse(404, {}, "")
        self.urls.append(url)
        return rf.HttpResponse(self.status, {"location": self.location}, "")


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rf.DomainThrottle, "wait", lambda self, domain: None)


def _files(tmp: Path, *, used: int = 20, complete: bool = True, rows: int = 50) -> list[str]:
    """Seed: ``rows`` rows per store (h0..). The sitemap lists h0-h9; the run fetched h10."""
    z = np.zeros
    seed = [
        st.StateRow(
            s,
            f"{i}{n}",
            "x",
            {"pdp_handle": f"h{n}"},
            z(st.TEXT_DIM, np.float32),
            z(st.CLIP_DIM, np.float32),
        )
        for i, s in enumerate((A, B), 1)
        for n in range(rows)
    ]
    st.write_state(st.IndexState(seed, {}, "t", {}), tmp / "seed.npz")
    raw = tmp / "raw"
    raw.mkdir()
    for i, s in enumerate((A, B), 1):
        listed = {"handles": [f"h{n}" for n in range(10)]}
        (raw / f"{s}__sitemap.json.gz").write_bytes(gzip.compress(json.dumps(listed).encode()))
        page = {"products": [{"id": int(f"{i}10"), "handle": "h10"}]}
        (raw / f"{s}__p0001.json.gz").write_bytes(gzip.compress(json.dumps(page).encode()))
    stores = [
        {"slug": s, "budget": 40, "requests": used, "sitemap_complete": complete} for s in (A, B)
    ]
    (tmp / "fetch.json").write_text(json.dumps({"stores": stores}), encoding="utf-8")
    return ["--seed", str(tmp / "seed.npz"), "--raw-dir", str(raw), "--fetch-summary",
            str(tmp / "fetch.json"), "--out", str(tmp / "out.json")]  # fmt: skip


def _run(tmp: Path, args: list[str], shop: Shop) -> dict:
    assert dc.main(args, get=shop) == 0
    return json.loads((tmp / "out.json").read_text(encoding="utf-8"))


def _by_store(out: dict) -> dict[str, dict]:
    return {s["store"]: s for s in out["stores"]}


def test_samples_only_unlisted_rows_that_were_not_fetched(tmp_path: Path) -> None:
    shop = Shop()
    args = [*_files(tmp_path, rows=26), "--quota", f"{A}=15", "--quota", f"{B}=8"]
    out = _run(tmp_path, args, shop)
    got = _by_store(out)
    assert (got[A]["candidates"], got[A]["sampled"], got[A]["dead"]) == (15, 15, 15)  # h11-h25
    assert (got[B]["candidates"], got[B]["sampled"], got[B]["dead"]) == (15, 8, 8)
    handles = {u.rsplit("/", 1)[1] for u in shop.urls if STORE_REGISTRY[A].domain in u}
    assert handles == {f"h{n}" for n in range(11, 26)}


def test_non_ascii_handles_match_the_sitemap_and_get_an_encoded_url(tmp_path: Path) -> None:
    """The feed stores the text, the sitemap lists its percent-encoding: a listed row is not a
    candidate, and an absent one is requested by its encoded URL."""
    args = _files(tmp_path, rows=11)  # h0-h9 listed, h10 fetched: no candidate yet
    vec = np.zeros
    seed = [
        st.StateRow(
            A,
            f"9{n}",
            "x",
            {"pdp_handle": h},
            vec(st.TEXT_DIM, np.float32),
            vec(st.CLIP_DIM, np.float32),
        )
        for n, h in enumerate(["blissterry\u2122-joggers", "gone-\u2122-top", "caf%C3%A9-top"])
    ]
    st.write_state(st.IndexState(seed, {}, "t", {}), tmp_path / "seed.npz")
    listed = {"handles": ["blissterry%E2%84%A2-joggers", "cafe\u0301-top"]}
    (tmp_path / "raw" / f"{A}__sitemap.json.gz").write_bytes(
        gzip.compress(json.dumps(listed).encode())
    )
    shop = Shop()
    out = _run(tmp_path, [*args, "--quota", f"{A}=15"], shop)
    assert _by_store(out)[A]["candidates"] == 1
    assert [u.rsplit("/", 1)[1] for u in shop.urls] == ["gone-%E2%84%A2-top"]


def test_the_sample_is_the_same_every_time(tmp_path: Path) -> None:
    args = [*_files(tmp_path), "--quota", f"{A}=15"]
    one, two = Shop(), Shop()
    _run(tmp_path, args, one)
    _run(tmp_path, args, two)
    assert one.urls == two.urls and len(set(one.urls)) == 15


def test_the_fetch_and_the_earlier_samples_count_against_the_budget(tmp_path: Path) -> None:
    args = _files(tmp_path, used=30)
    early = tmp_path / "early.json"
    sent = {"200": 4, "404": 1, "network_error": 2, "robots_disallow": 0}  # redirect hops included
    rows = [{"store": A, "status": s, "requests": n} for s, n in sent.items()]
    early.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    shop = Shop()
    out = _run(tmp_path, [*args, "--quota", f"{A}=15", "--earlier", str(early)], shop)
    assert len(shop.urls) == 2  # 40 - 30 - 7 requests that were really sent - robots.txt
    assert _by_store(out)[A]["requests_left"] == 3


def test_no_budget_left_sends_nothing(tmp_path: Path) -> None:
    shop = Shop()
    out = _run(tmp_path, [*_files(tmp_path, used=41), "--quota", f"{A}=15"], shop)
    assert shop.urls == [] and _by_store(out)[A]["sampled"] == 0


def test_redirect_hops_cannot_pass_the_budget(tmp_path: Path) -> None:
    shop = Shop(301, f"https://{STORE_REGISTRY[A].domain}/products/other")
    out = _run(tmp_path, [*_files(tmp_path, used=30), "--quota", f"{A}=10"], shop)
    assert len(shop.urls) == 9  # the hard cap with robots.txt, although every link wanted more hops
    got = _by_store(out)[A]
    assert got["statuses"][dc.BUDGET_USED] > 0 and got["dead"] == 0
    assert got["unverifiable"] == 10
    assert sum(r["requests"] for r in out["rows"]) == 10  # a blocked request was never sent


def _links(*handles: str) -> list[dict[str, str]]:
    host = STORE_REGISTRY[A].domain
    return [
        {"store": A, "article_id": str(i), "url": f"https://{host}/products/{h}"}
        for i, h in enumerate(handles)
    ]


def test_a_blocked_request_never_changes_an_earlier_link_to_the_same_page() -> None:
    """Link a really reached the shared page and lost the network; link b was blocked before it."""
    sent: list[str] = []

    def get(url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return rf.HttpResponse(404, {}, "")
        sent.append(url)
        if url.endswith("/collections/all"):
            raise rf.NetworkError("timed out")
        return rf.HttpResponse(301, {"location": "/collections/all"}, "")

    rows = dc.run(_links("a", "b"), {A: 4}, get)["rows"]
    assert [(r["status"], r["requests"]) for r in rows] == [
        ("network_error", 3),  # with robots.txt
        ("budget_used", 1),
    ]
    assert len(sent) == 3


def test_the_same_link_twice_is_counted_for_the_one_that_was_sent() -> None:
    def get(url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return rf.HttpResponse(404, {}, "")
        raise rf.NetworkError("timed out")

    rows = dc.run(_links("a", "a"), {A: 2}, get)["rows"]
    assert [(r["status"], r["requests"]) for r in rows] == [
        ("network_error", 2),  # with robots.txt
        ("budget_used", 0),
    ]


def test_a_store_without_a_complete_sitemap_has_no_candidates(tmp_path: Path) -> None:
    shop = Shop()
    out = _run(tmp_path, [*_files(tmp_path, complete=False), "--quota", f"{A}=15"], shop)
    assert shop.urls == [] and _by_store(out)[A]["candidates"] is None


def test_a_429_stops_the_store(tmp_path: Path) -> None:
    shop = Shop(429)
    out = _run(tmp_path, [*_files(tmp_path), "--quota", f"{A}=15"], shop)
    assert len(shop.urls) == 1
    assert _by_store(out)[A]["statuses"] == {"429": 1, "skipped_after_429": 14}


def test_the_default_pace_is_the_slow_stores_pace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[float] = []
    monkeypatch.setattr(rf.DomainThrottle, "wait", lambda self, d: seen.append(self.min_interval))
    _run(tmp_path, [*_files(tmp_path), "--quota", f"{A}=1"], Shop())
    assert seen and min(seen) >= 3.0


@pytest.mark.parametrize("quota", ["nostore=5", f"{A}=0", f"{A}=x", A, f"{A}=41"])
def test_a_bad_quota_is_refused(tmp_path: Path, quota: str) -> None:
    shop = Shop()
    assert dc.main([*_files(tmp_path), "--quota", quota], get=shop) == 2 and shop.urls == []


def test_a_missing_earlier_report_is_refused(tmp_path: Path) -> None:
    """Its requests are unknown, so the budget left is unknown too."""
    shop = Shop()
    args = [*_files(tmp_path), "--quota", f"{A}=5", "--earlier", str(tmp_path / "none.json")]
    assert dc.main(args, get=shop) == 2 and shop.urls == []


def test_the_workflow_runs_it_after_both_samples_and_keeps_the_result() -> None:
    wf = yaml.safe_load(
        (ROOT / ".github/workflows/catalogue-refresh.yml").read_text(encoding="utf-8")
    )
    steps = wf["jobs"]["build"]["steps"]
    runs = [str(s.get("run", "")) for s in steps]
    at = next(i for i, r in enumerate(runs) if "drop_candidate_sample.py" in r)
    assert max(i for i, r in enumerate(runs) if "dead_link_sample.py" in r) < at
    assert steps[at]["continue-on-error"] is True and "needs.seed.result" in steps[at]["if"]
    assert f"{A}=15" in runs[at] and "set -o pipefail" in runs[at]
    assert f"--cap {A}=60" in runs[at] and runs[at].count("--cap") == 1
    assert runs[at].count("--earlier dead_links") == 2
    upload = next(s for s in steps if s.get("with", {}).get("name") == "catalogue-refresh-state")
    assert "dead_links_dropped.json" in upload["with"]["path"]


def _summary(tmp: Path, **run: int) -> None:
    f = json.loads((tmp / "fetch.json").read_text(encoding="utf-8"))
    (tmp / "fetch.json").write_text(json.dumps({**f, **run}), encoding="utf-8")


def test_a_fetch_held_back_leaves_room_inside_the_normal_budget(tmp_path: Path) -> None:
    """Dispatched with a lower override (fetch budget 40 here), the store's normal 60 is the cap."""
    args = [*_files(tmp_path, used=41), "--quota", f"{A}=15", "--quota", f"{B}=8"]
    _summary(tmp_path, requests_per_store=60)
    out = _run(tmp_path, [*args, "--cap", f"{A}=60"], Shop())
    assert _by_store(out)[A]["sampled"] == 15 and _by_store(out)[A]["requests_left"] == 19
    assert _by_store(out)[B]["sampled"] == 0  # no cap given: its recorded budget counts


def test_a_cap_never_passes_the_run_limit(tmp_path: Path) -> None:
    args = [*_files(tmp_path, used=41), "--quota", f"{A}=15", "--cap", f"{A}=60"]
    _summary(tmp_path, requests_per_store=45)
    assert _by_store(_run(tmp_path, args, Shop()))[A]["sampled"] == 4


@pytest.mark.parametrize("status", ["429", "skipped_after_429"])
def test_a_store_that_answered_429_in_an_earlier_sample_is_left_alone(
    tmp_path: Path, status: str
) -> None:
    args = [*_files(tmp_path), "--quota", f"{A}=15", "--quota", f"{B}=8"]
    early = tmp_path / "early.json"
    rows = [{"store": A, "status": status, "requests": 1}]
    early.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    shop = Shop()
    out = _by_store(_run(tmp_path, [*args, "--earlier", str(early)], shop))
    assert (out[A]["sampled"], out[B]["sampled"]) == (0, 8)
    assert all(STORE_REGISTRY[B].domain in u for u in shop.urls)


def test_a_store_that_answered_429_in_the_fetch_is_left_alone(tmp_path: Path) -> None:
    args = [*_files(tmp_path), "--quota", f"{A}=15", "--cap", f"{A}=60"]
    f = json.loads((tmp_path / "fetch.json").read_text(encoding="utf-8"))
    f["stores"][0]["http_429"] = 1
    (tmp_path / "fetch.json").write_text(json.dumps({**f, "requests_per_store": 60}), "utf-8")
    shop = Shop()
    _run(tmp_path, args, shop)
    assert shop.urls == []


def test_an_earlier_report_without_request_counts_is_refused(tmp_path: Path) -> None:
    early = tmp_path / "early.json"
    early.write_text(json.dumps({"rows": [{"store": A, "status": "200"}]}), encoding="utf-8")
    shop = Shop()
    args = [*_files(tmp_path), "--quota", f"{A}=5", "--earlier", str(early)]
    assert dc.main(args, get=shop) == 2 and shop.urls == []


def test_the_cap_is_the_number_given_not_the_run_limit(tmp_path: Path) -> None:
    args = [*_files(tmp_path, used=41), "--quota", f"{A}=15", "--cap", f"{A}=45"]
    _summary(tmp_path, requests_per_store=60)
    assert _by_store(_run(tmp_path, args, Shop()))[A]["requests_left"] == 4


@pytest.mark.parametrize("flag", ["--quota", "--cap"])
def test_a_repeated_store_is_refused(tmp_path: Path, flag: str) -> None:
    shop = Shop()
    args = [*_files(tmp_path), "--quota", f"{B}=1", flag, f"{A}=5", flag, f"{A}=6"]
    assert dc.main(args, get=shop) == 2 and shop.urls == []


@pytest.mark.parametrize(
    ("status", "column"),
    [(404, "dead"), (410, "dead"), (200, "alive"), (403, "unverifiable"), (500, "unverifiable")],
)
def test_each_answer_lands_in_its_column(tmp_path: Path, status: int, column: str) -> None:
    out = _run(tmp_path, [*_files(tmp_path), "--quota", f"{A}=5"], Shop(status))
    got = _by_store(out)[A]
    assert got[column] == 5 and got["dead"] + got["alive"] + got["unverifiable"] == 5
    assert len(out["rows"]) == 5


def test_www_and_bare_host_share_one_budget(tmp_path: Path) -> None:
    domain = STORE_REGISTRY[A].domain
    other = domain[4:] if domain.startswith("www.") else f"www.{domain}"
    shop = Shop(301, f"https://{other}/products/x")
    _run(tmp_path, [*_files(tmp_path, used=34), "--quota", f"{A}=4"], shop)
    assert len(shop.urls) == 4  # 6 left, two of them for the robots.txt of both hosts


def test_an_unreadable_seed_is_refused(tmp_path: Path) -> None:
    args = [*_files(tmp_path), "--quota", f"{A}=5"]
    (tmp_path / "seed.npz").write_bytes(b"broken")
    shop = Shop()
    assert dc.main(args, get=shop) == 2 and shop.urls == []
