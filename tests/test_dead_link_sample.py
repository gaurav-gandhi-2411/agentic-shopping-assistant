"""scripts/ops/dead_link_sample.py: polite per-domain check and the seeded sample. Hermetic."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import dead_link_sample as dl  # noqa: E402
import delta_fetch as df  # noqa: E402
import refresh_feed as rf  # noqa: E402

from src.config.store_registry import (  # noqa: E402
    STORE_REGISTRY,
    public_stores,
    refreshable_stores,
)
from src.refresh import dead_links as dead  # noqa: E402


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


def test_sample_from_state_covers_carried_over_rows_and_flags_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The would-be index is sampled, one per store first; a row unchanged since the previous
    state is flagged carried_over, a new or changed one is not."""
    monkeypatch.setattr(dl, "PER_STORE", 2)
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
    assert [r["store"] for r in everything] == [a, b]  # one link per store
    assert [r["population"] for r in everything] == [3, 2]


def test_the_two_samples_of_a_run_stay_inside_what_the_fetch_set_aside(tmp_path: Path) -> None:
    from src.refresh import state as st

    stores = sorted(public_stores() & refreshable_stores())
    rows = [(s, 100 * k + i, st.SEED_CONTENT_HASH) for k, s in enumerate(stores) for i in range(9)]
    _state(tmp_path / "s.npz", rows)
    general = Counter(r["store"] for r in dl.make_sample_from_state(tmp_path / "s.npz"))
    carried = dl.make_sample_from_state(tmp_path / "s.npz", carried_only=True)
    assert dl.PER_STORE + dl.PER_STORE_CARRIED == df.SAMPLE_LINKS
    assert set(general.values()) == {1} and len(general) == len(stores) and len(carried) == 40
    few = [r for r in rows if r[0] in stores[:3]]
    _state(tmp_path / "few.npz", few)
    carried = dl.make_sample_from_state(tmp_path / "few.npz", carried_only=True)
    assert set(Counter(r["store"] for r in carried).values()) == {5}


def test_dead_rates_raw_and_weighted_by_the_share_of_the_population() -> None:
    def row(store: str, status: str, population: int) -> dict:
        return {"store": store, "status": status, "population": population}

    rows = [row("big", "200", 900)] * 4 + [row("big", "404", 900)]  # 20% dead, 90% of the rows
    rows += [row("small", "redirect_to_non_product:homepage", 100)]  # 100% dead, 10%
    rows += [row("unjudged", "network_error", 5000)]
    assert dead.dead_rates(rows) == {"raw": round(2 / 6, 4), "weighted": 0.28}
    assert dead.dead_rates([row("x", "429", 1)]) == {"raw": None, "weighted": None}


@pytest.mark.parametrize(
    ("target", "status"),
    [
        ("/products/other", "200"),
        ("/collections/sale", "redirect_to_non_product:collection"),
        ("/", "redirect_to_non_product:homepage"),
        ("/search?q=x", "redirect_to_non_product:search"),
        ("/pages/gone", "redirect_to_non_product:other"),
    ],
)
def test_where_a_redirect_ends_decides(target: str, status: str) -> None:
    def get(url: str, headers: dict, timeout: float) -> rf.HttpResponse:
        if url.endswith("/products/gone"):
            return rf.HttpResponse(301, {"location": target}, "")
        return rf.HttpResponse(200, {}, "")

    dom = STORE_REGISTRY["libas"].domain
    link = {"store": "libas", "article_id": "1", "url": f"https://{dom}/products/gone"}
    out = dl.check([link], get, rf.DomainThrottle(clock=lambda: 0.0, sleep=lambda s: None))
    assert out["rows"][0]["status"] == status and bool(out["dead"]) == (status != "200")


def test_robots_txt_the_fetch_read_is_used_and_not_asked_for_again() -> None:
    urls: list[str] = []

    def get(url: str, headers: dict, timeout: float) -> rf.HttpResponse:
        urls.append(url)
        return rf.HttpResponse(200, {}, "")

    dom = STORE_REGISTRY["libas"].domain
    links = [
        {"store": "libas", "article_id": h, "url": f"https://{dom}/products/{h}"} for h in ("a", "b")
    ]
    fetch = {"stores": [{"slug": "libas", "robots_txt": {dom: "User-agent: *\nDisallow: /products/b"}}]}
    th = rf.DomainThrottle(clock=lambda: 0.0, sleep=lambda s: None)
    out = dl.check(links, get, th, robots_txt=dl.robots_of(fetch))
    assert urls == [links[0]["url"]]
    assert [r["status"] for r in out["rows"]] == ["200", "robots_disallow"]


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


def test_check_records_the_requests_and_the_final_url_of_each_link() -> None:
    """A later sample subtracts them from the store's budget; a redirect costs one more request."""
    a = "https://a.example"

    def get(url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return rf.HttpResponse(200, {}, "User-agent: *\nDisallow: /products/blocked\n")
        if url.endswith("/moved"):
            return rf.HttpResponse(302, {"location": "/collections/all"}, "")
        return rf.HttpResponse(200, {}, "ok")

    sample = [
        {"store": "a", "article_id": str(n), "url": f"{a}/products/{h}"}
        for n, h in enumerate(("x", "moved", "blocked"))
    ]
    rows = dl.check(sample, get, _throttle())["rows"]
    assert [r["requests"] for r in rows] == [2, 2, 0]  # robots.txt counts for the first link
    assert [r["final_url"] for r in rows] == [f"{a}/products/x", f"{a}/collections/all", ""]


def test_a_request_without_an_answer_still_counts() -> None:
    def get(url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return rf.HttpResponse(404, {}, "")
        raise rf.NetworkError("timeout")

    sample = [{"store": "a", "article_id": "1", "url": "https://a.example/products/x"}]
    row = dl.check(sample, get, _throttle())["rows"][0]
    assert (row["status"], row["requests"]) == ("network_error", 2)  # robots.txt and the page


def test_a_429_on_the_robots_txt_of_a_redirect_host_stops_the_store() -> None:
    """The www alias is the same store: after its 429 the bare host is not contacted either."""
    seen: list[str] = []

    def get(url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        seen.append(url)
        if url == "https://www.shop.com/robots.txt":
            return rf.HttpResponse(429, {}, "")
        if url.endswith("/robots.txt"):
            return rf.HttpResponse(404, {}, "")
        return rf.HttpResponse(301, {"location": url.replace("//", "//www.")}, "")

    links = [{"store": "s", "article_id": n, "url": f"https://shop.com/products/{n}"} for n in "ab"]
    rows = dl.check(links, get, rf.DomainThrottle(1.0, clock=lambda: 0.0, sleep=lambda s: None))[
        "rows"
    ]
    assert [(r["status"], r["requests"]) for r in rows] == [
        ("skipped_after_429", 3),  # robots.txt, the page, the alias's robots.txt
        ("skipped_after_429", 0),
    ]
    assert seen[-1] == "https://www.shop.com/robots.txt"


def _cli_check(tmp_path: Path, stores: list[str], *extra: str) -> tuple[dict, list[str]]:
    """Run ``check`` from the command line on one link per store; return (report, URLs asked for)."""
    sample = [
        {"store": s, "article_id": s, "url": f"https://{s}.example/products/p"} for s in stores
    ]
    (tmp_path / "sample.json").write_text(json.dumps(sample), encoding="utf-8")
    seen: list[str] = []

    def get(url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        seen.append(url)
        return rf.HttpResponse(404, {}, "")

    out = tmp_path / "out.json"
    args = ["check", "--sample", str(tmp_path / "sample.json"), "--out", str(out), *extra]
    assert dl.main(args, get=get) == 0
    return json.loads(out.read_text(encoding="utf-8")), seen


@pytest.fixture()
def fetch_json(tmp_path: Path) -> str:
    stores = [
        {"slug": s, "http_429": n, "budget": 40, "requests": 5}
        for s, n in {"a": 0, "b": 1, "c": 0, "d": 0}.items()
    ]
    path = tmp_path / "fetch.json"
    path.write_text(json.dumps({"stores": stores}), encoding="utf-8")
    return str(path)


def test_a_store_that_answered_429_to_the_fetch_is_not_asked_again(
    tmp_path: Path, fetch_json: str
) -> None:
    out, seen = _cli_check(tmp_path, ["a", "b"], "--fetch-summary", fetch_json)
    assert out["per_store"] == {"a": {"404": 1}, "b": {"skipped_after_429": 1}}
    assert not [u for u in seen if "b.example" in u]  # not even its robots.txt
    assert [r["requests"] for r in out["rows"]] == [2, 0]


def test_a_store_that_answered_429_to_an_earlier_sample_is_not_asked_again(
    tmp_path: Path, fetch_json: str
) -> None:
    rows = [
        {"store": "a", "status": "404", "requests": 2},
        {"store": "c", "status": "429", "requests": 2},
        {"store": "d", "status": "skipped_after_429", "requests": 1},  # its robots.txt said 429
    ]
    early = tmp_path / "early.json"
    early.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    out, seen = _cli_check(
        tmp_path, ["a", "b", "c", "d"], "--fetch-summary", fetch_json, "--earlier", str(early)
    )
    assert {s for s, c in out["per_store"].items() if c == {"skipped_after_429": 1}} == set("bcd")
    assert {u.split("/")[2] for u in seen} == {"a.example"}


def test_an_unreadable_record_of_the_run_sends_nothing(tmp_path: Path, fetch_json: str) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    for extra in (["--fetch-summary", str(broken)], ["--earlier", str(tmp_path / "missing.json")]):
        with pytest.raises((ValueError, OSError)):
            _cli_check(tmp_path, ["a"], *extra)


def test_the_workflow_tells_every_sample_what_the_run_already_heard() -> None:
    root = Path(__file__).resolve().parents[1]
    text = (root / ".github" / "workflows" / "catalogue-refresh.yml").read_text(encoding="utf-8")
    joined = text.replace("\\\n", " ")
    checks = [x for x in joined.splitlines() if "dead_link_sample.py check" in x]
    assert len(checks) == 2
    assert all("--fetch-summary fetch.json" in x for x in checks)
    assert all("$EARLIER" in x for x in checks)
    steps = [
        s
        for s in text.split("      - name: ")
        if ("_sample.py" in s or "drop_evidence.py" in s) and "| tee" in s
    ]
    evidence, general, carried = steps
    assert "--fetch-summary fetch.json" in evidence  # the first to ask after the fetch
    assert 'EARLIER="--earlier dead_links_evidence.json"' in general
    assert "--earlier dead_links.json" in carried and "dead_links_evidence.json" in carried
    assert len(steps) == 3
    assert all("set -o pipefail" in s for s in steps)  # a refused record must not look green


@pytest.mark.parametrize(
    ("body", "stock"),
    [
        ('{"availability": "https://schema.org/OutOfStock"}', "sold_out"),
        ('{"availability":"http:\\/\\/schema.org\\/OutOfStock"}', "sold_out"),
        ('<link itemprop="availability" href="https://schema.org/SoldOut">', "sold_out"),
        ('"schema.org/OutOfStock", "schema.org/InStock"', "unknown"),  # whose stock is which?
        ('"schema.org/OutOfStock" <!-- "schema.org/InStock" -->', "sold_out"),
        ('"schema.org/Discontinued"', "sold_out"),
        ('"schema.org/InStock"', "in_stock"),
        ('"schema.org/LimitedAvailability"', "in_stock"),
        ("<p>Sold out in other shops</p>", "unknown"),
        ("", "unknown"),
    ],
)
def test_stock_of_a_page(body: str, stock: str) -> None:
    assert dead.page_stock(body) == stock


def _ld(*nodes: dict) -> str:
    return "".join(f'<script type="application/ld+json">{json.dumps(n)}</script>' for n in nodes)


def _product(handle: str | None, *stock: str, **kw: object) -> dict:
    offers = [{"@type": "Offer", "availability": s} for s in stock]
    url = {"url": f"https://shop.test/products/{handle}?variant=1"} if handle else {}
    return {"@type": "Product", "offers": offers, **url, **kw}


OUT, IN = "https://schema.org/OutOfStock", "http://schema.org/InStock"


@pytest.mark.parametrize(
    ("body", "stock"),
    [
        (_ld(_product("a", OUT), _product("b", IN)), "sold_out"),  # a related product on the same page
        (_ld(_product("a", OUT)) + f'<link itemprop="availability" href="{IN}">', "sold_out"),
        (_ld(_product("a", OUT, isRelatedTo=[_product("b", IN)])), "sold_out"),
        (_ld(_product("a", OUT, IN)), "in_stock"),  # one size is left
        (_ld({"@graph": [{"@type": "WebPage"}, _product("a", "OutOfStock")]}), "sold_out"),
        (_ld({"@type": "ProductGroup", "url": "/products/a", "hasVariant": [_product("a", OUT), _product("a", IN)]}), "in_stock"),
        (_ld(_product(None, OUT)), "sold_out"),  # one product, no address: it is the page's own
        (_ld(_product(None, OUT), _product("b", IN)), "sold_out"),
        (_ld(_product(None, OUT), _product(None, IN)), "unknown"),
        (_ld(_product("b", IN)), "unknown"),  # only another product
        (_ld(_product("a")), "unknown"),
        (_ld({"@type": ["Product", "Thing"], "url": "/products/A", "offers": {"availability": OUT}}), "sold_out"),
        ('<script type="application/ld+json">{broken "schema.org/OutOfStock"</script>', "sold_out"),
    ],
)
def test_only_the_pages_own_product_counts(body: str, stock: str) -> None:
    assert dead.page_stock(body, "https://shop.test/products/a") == stock


@pytest.mark.parametrize(
    "word", ["InStock", "InStoreOnly", "LimitedAvailability", "OnlineOnly", "PreOrder", "PreSale", "BackOrder"]
)
def test_every_word_for_sale(word: str) -> None:
    body = _ld(_product("a", OUT, f"https://schema.org/{word}"))
    assert dead.page_stock(body, "https://shop.test/products/a") == "in_stock"


def test_the_sample_counts_sold_out_pages_apart_and_never_as_dead() -> None:
    answers = {
        "a": rf.HttpResponse(200, {}, _ld(_product("a", OUT), _product("b", IN))),
        "b": rf.HttpResponse(200, {}, '"schema.org/InStock"'),
        "c": rf.HttpResponse(404, {}, '"schema.org/OutOfStock"'),
        "d": rf.HttpResponse(200, {}, "no word about stock"),
    }

    def get(url: str, headers: dict, timeout: float) -> rf.HttpResponse:
        return answers.get(url.rsplit("/", 1)[1], rf.HttpResponse(404, {}, ""))

    sample = [{"store": "libas", "article_id": x, "url": f"https://www.libas.in/products/{x}"} for x in answers]
    th = rf.DomainThrottle(clock=lambda: 0.0, sleep=lambda s: None)
    got = dl.check(sample, get, th)
    assert got["sold_out"] == 1 and got["stock_unknown"] == 1
    assert got["sold_out_per_store"] == {"libas": 1}
    assert got["status_counts"] == {"200": 3, "404": 1}
    assert [r["article_id"] for r in got["dead"]] == ["c"]
    assert [r["stock"] for r in got["rows"]] == ["sold_out", "in_stock", "", "unknown"]
