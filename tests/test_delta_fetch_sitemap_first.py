"""Sitemap first for a store that has rows but no saved crawl position (first-gated-rollout.md,
amendment 2026-12-27). Hermetic: fake HTTP, fake clock; the builder runs for real on the result."""

from __future__ import annotations

import gzip
import json
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
sys.path.insert(0, str(Path(__file__).parent))
import delta_fetch as df  # noqa: E402
import refresh_feed as rf  # noqa: E402
from incremental_build import load_feeds  # noqa: E402
from test_delta_fetch import (  # noqa: E402
    COMPLETE,
    DOM,
    NOW,
    PAGE,
    REC,
    ROBOTS,
    Net,
    _Emb,
    _prepare,
    _prev,
    fetcher,
    product_sitemap,
    sitemap_index,
)

from src.refresh import incremental as inc  # noqa: E402
from src.refresh import state as st  # noqa: E402

LM = "2026-12-01T00:00:00+00:00"
OK_404 = rf.HttpResponse(404, {}, "gone")


def _served(n: int) -> st.IndexState:
    """A seeded base: ids 1..n, handle ``h<id>``, the served-seed content hash, no store meta."""
    state = _prev(n)
    for r in state.rows:
        r.row["pdp_handle"] = f"h{r.article_id}"
        r.content_hash = st.SEED_CONTENT_HASH
    state.store_meta = {}
    return state


def _feed(ids: list[int]) -> rf.HttpResponse:
    products = [
        {"id": i, "handle": f"h{i}", "title": f"P{i}", "updated_at": LM, "product_type": "Kurta",
         "body_html": "", "tags": [], "variants": [{"price": "100", "available": True}], "images": []}
        for i in ids
    ]  # fmt: skip
    return rf.HttpResponse(200, {}, json.dumps({"products": products}))


def _handler(  # noqa: ANN202
    listed: list[int],
    feed: list[int],
    children: int = 1,
    answers: dict[str, rf.HttpResponse] | None = None,
):
    """A store whose sitemap lists ``listed`` (over ``children`` files) and whose feed has ``feed``.

    ``answers``: URL part -> response that replaces the normal one."""

    def handler(url: str) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return ROBOTS
        for part, resp in (answers or {}).items():
            if part in url:
                return resp
        if url.endswith("/sitemap.xml"):
            names = [f"sitemap_products_{i}.xml" for i in range(1, children + 1)]
            return rf.HttpResponse(200, {}, sitemap_index(*names))
        if "sitemap_products_" in url:
            i = int(url.rsplit("_", 1)[1].split(".")[0])
            part_ids = listed[i - 1 :: children]
            return rf.HttpResponse(200, {}, product_sitemap({f"h{n}": LM for n in part_ids}))
        assert "/products.json" in url, url
        page = int(url.rsplit("page=", 1)[1])
        return _feed(feed[(page - 1) * PAGE : page * PAGE])

    return handler


def _run(tmp_path: Path, net: Net, base: st.IndexState, requests: int = 60) -> tuple[dict, dict]:
    """Fetch then build; returns ``(fetch row, builder's store report)``."""
    row = df.fetch_store(fetcher(net), REC, None, requests, tmp_path)
    res = inc.build_incremental(load_feeds({"stores": [row]}, tmp_path), base, _prepare, _Emb())
    return row, res.report["stores"][0]


def test_a_seeded_store_with_no_position_reads_its_sitemap_then_crawls(tmp_path: Path) -> None:
    net = Net(_handler(list(range(1, 41)), list(range(1, 41))))
    row, _ = _run(tmp_path, net, _served(40))
    paths = [u.split(REC.domain or "", 1)[1].split("?")[0] for u in net.urls]
    assert paths == ["/robots.txt", "/sitemap.xml", "/sitemap_products_1.xml", "/products.json"]
    assert row["mode"] == "sitemap+crawl" and row["status"] == rf.OK
    assert row["sitemap_complete"] is True and row["sitemap_product_count"] == 40
    # the crawl still refetches the rows: seeded prices must not be frozen by a lastmod baseline
    assert row["items"] == 40 and row["meta"]["crawl"] == "complete"


def test_a_complete_sitemap_allows_drops(tmp_path: Path) -> None:
    # 8 of 40 served rows are gone (exactly 20%: no trigger), 30 new products are listed.
    alive = [*range(1, 33), *range(101, 131)]
    row, rep = _run(tmp_path, Net(_handler(alive, alive, children=2)), _served(40))
    assert row["status"] == rf.OK
    assert rep["sitemap_note"] == "applied" and rep["sitemap_dropped"] == 8
    assert rep["previous_known_source"] == "seeded_served" and rep["carry_reason"] == ""


UNUSABLE = [
    ({"/sitemap.xml": OK_404}, "missing"),
    ({"/sitemap.xml": rf.HttpResponse(200, {}, "")}, "index empty body"),
    ({"/sitemap.xml": rf.HttpResponse(200, {}, "<urlset></urlset>")}, "lists nothing"),
    (
        {"/sitemap.xml": rf.HttpResponse(200, {}, sitemap_index("sitemap_products_1.xml")[:-15])},
        "index cut off",
    ),
    (
        {
            "/sitemap.xml": rf.HttpResponse(
                200,
                {},
                sitemap_index("sitemap_products_1.xml").replace(
                    "</sitemapindex>",
                    "<sitemap><loc>https://cdn.example/sitemap_products_2.xml</loc></sitemap></sitemapindex>",
                ),
            )
        },
        "a product child on another host",
    ),
    (
        {
            "/sitemap.xml": rf.HttpResponse(
                200,
                {},
                sitemap_index("sitemap_products_1.xml", "sitemap_products_2.xml").replace(
                    "https://", "http://", 1
                ),
            )
        },
        "a product child that is not https",
    ),
    (
        {
            "sitemap_products_2.xml": rf.HttpResponse(
                200, {}, sitemap_index("sitemap_products_1.xml")
            )
        },
        "an index where a child belongs",
    ),
    ({"sitemap_products_2.xml": OK_404}, "one child missing"),
    ({"sitemap_products_2.xml": rf.HttpResponse(200, {}, "")}, "one child empty body"),
    ({"sitemap_products_2.xml": rf.HttpResponse(200, {}, "<html>hi</html>")}, "one child HTML"),
    ({"sitemap_products_2.xml": rf.HttpResponse(200, {}, "<!DOCTYPE x>")}, "one child invalid"),
    (
        {
            "sitemap_products_2.xml": rf.HttpResponse(
                200, {}, product_sitemap({f"h{n}": LM for n in range(2, 40, 2)})[:-9]
            )
        },
        "one child cut off",
    ),
]


@pytest.mark.parametrize(("answers", "why"), UNUSABLE, ids=[w for _, w in UNUSABLE])
def test_an_unusable_sitemap_carries_every_row_alerts_and_the_crawl_still_runs(
    tmp_path: Path, answers: dict[str, rf.HttpResponse], why: str
) -> None:
    """Listed >= 80% of the base in every child case, so only the completeness check protects the rows."""
    listed = list(range(1, 201))
    net = Net(_handler(listed, [1, 2, 3, 4], children=2, answers=answers))
    row = df.fetch_store(fetcher(net), REC, None, 60, tmp_path)
    res = inc.build_incremental(
        load_feeds({"stores": [row]}, tmp_path), _served(40), _prepare, _Emb()
    )
    rep = res.report["stores"][0]
    assert row["status"] == rf.OK and row["items"] == 4
    assert not row.get("sitemap_complete") and "sitemap not usable" in row["detail"]
    assert rep["sitemap_dropped"] == 0 and rep["dropped"] == 0 and rep["kept"] == 40
    assert rep["sitemap_note"] == "sitemap_not_complete"
    assert [a["slug"] for a in res.report["sitemap_alerts"]] == [REC.slug]
    assert not list(tmp_path.glob("*__sitemap.json.gz"))


def test_a_trailing_comment_or_a_self_closed_child_is_still_a_whole_sitemap(tmp_path: Path) -> None:
    index = (
        sitemap_index("sitemap_products_1.xml", "sitemap_products_2.xml") + "\n<!-- made by x -->\n"
    )
    answers = {
        "/sitemap.xml": rf.HttpResponse(200, {}, index),
        "sitemap_products_2.xml": rf.HttpResponse(
            200, {}, '<?xml version="1.0"?><urlset xmlns="x"/>'
        ),
    }
    first_child = [i for n in range(1, 41) for i in (n, 900 + n)]  # every other one: 1..40
    row, rep = _run(tmp_path, Net(_handler(first_child, [], 2, answers)), _served(40), 1 + 3)
    assert row["sitemap_complete"] is True and rep["sitemap_note"] == "applied"


def test_an_uppercase_closing_tag_is_still_a_whole_sitemap(tmp_path: Path) -> None:
    child = product_sitemap({f"h{n}": LM for n in range(2, 41, 2)}).replace(
        "</urlset>", "</URLSET>"
    )
    answers = {"sitemap_products_2.xml": rf.HttpResponse(200, {}, child)}
    row, rep = _run(tmp_path, Net(_handler([*range(1, 41)], [], 2, answers)), _served(40), 1 + 3)
    assert row["sitemap_complete"] is True and rep["sitemap_note"] == "applied"


def test_a_sitemap_robots_txt_disallows_is_not_fetched_and_the_crawl_still_runs(
    tmp_path: Path,
) -> None:
    robots = rf.HttpResponse(200, {}, "User-agent: *\nDisallow: /sitemap.xml\n")
    clean = _handler([1, 2, 3, 4], [1, 2, 3, 4])
    net = Net(lambda url: robots if url.endswith("/robots.txt") else clean(url))
    row, rep = _run(tmp_path, net, _served(4))
    assert net.count("sitemap") == 0 and net.count("/products.json") >= 1
    assert row["status"] == rf.OK and row["items"] == 4
    assert rep["sitemap_note"] == "sitemap_not_complete" and rep["dropped"] == 0


def test_rows_missing_from_an_unusable_sitemap_and_from_the_feed_are_carried(
    tmp_path: Path,
) -> None:
    # Neither the half-read sitemap nor the complete feed lists ids 5..40.
    net = Net(_handler([1, 2, 3, 4], [1, 2, 3, 4], 2, {"sitemap_products_2.xml": OK_404}))
    row, rep = _run(tmp_path, net, _served(40))
    assert row["meta"]["crawl"] == "complete"
    assert rep["dropped"] == 0 and rep["retained"] == 36


@pytest.mark.parametrize(
    "resp",
    [
        rf.HttpResponse(429, {}, ""),
        rf.HttpResponse(403, {}, "checking your browser"),
        rf.HttpResponse(430, {}, "rejected"),
        rf.HttpResponse(401, {}, "no"),
        rf.HttpResponse(500, {}, "oops"),
    ],
    ids=["429", "challenge", "430", "401", "500"],
)
@pytest.mark.parametrize("where", ["/sitemap.xml", "sitemap_products_2.xml"])
def test_a_refusal_on_the_sitemap_stops_the_store(
    tmp_path: Path, resp: rf.HttpResponse, where: str
) -> None:
    net = Net(_handler([1, 2], [1, 2], children=2, answers={where: resp}))
    row, rep = _run(tmp_path, net, _served(30))
    assert net.count("/products.json") == 0  # no request after the store said stop
    assert row["meta"] is None and row["status"] in (rf.RATE_LIMITED, rf.CHALLENGE, rf.HTTP_ERROR)
    assert rep["dropped"] == 0 and rep["carried_over"] == 30


def test_a_budget_that_ends_inside_the_sitemap_drops_nothing_and_saves_no_position(
    tmp_path: Path,
) -> None:
    net = Net(_handler([1, 2, 3], [1, 2, 3], children=5))
    row, rep = _run(tmp_path, net, _served(30), requests=4)
    assert len(net.urls) == 4  # robots.txt included
    assert row["status"] == df.PARTIAL and row["meta"] is None
    assert rep["dropped"] == 0 and rep["carried_over"] == 30  # next run reads the sitemap again


def test_a_budget_that_ends_with_the_sitemap_still_allows_its_drops(tmp_path: Path) -> None:
    net = Net(_handler(list(range(1, 28)), [], children=2))
    row, rep = _run(tmp_path, net, _served(30), requests=1 + 3)  # robots, index, 2 children
    assert net.count("/products.json") == 0 and row["status"] == df.PARTIAL
    assert row["meta"]["crawl"] == "partial" and row["meta"]["next_page"] == 1
    assert rep["sitemap_dropped"] == 3 and rep["retained"] == 27


def test_a_429_on_the_first_page_keeps_the_complete_sitemap(tmp_path: Path) -> None:
    net = Net(
        _handler(list(range(1, 28)), [], answers={"/products.json": rf.HttpResponse(429, {}, "")})
    )
    row, rep = _run(tmp_path, net, _served(30))
    assert row["status"] == df.PARTIAL and "429" in row["detail"] and row["items"] == 0
    assert rep["sitemap_dropped"] == 3 and rep["retained"] == 27


def test_libas_never_drops_through_a_page_pass(tmp_path: Path) -> None:
    """The whole feed is read and lacks 20 rows the sitemap still lists: all 20 are carried."""
    assert REC.slug == "libas"
    net = Net(_handler(list(range(1, 41)), list(range(1, 21))))
    row, rep = _run(tmp_path, net, _served(40), requests=70)
    assert row["meta"]["crawl"] == "complete" and row["items"] == 20
    assert rep["dropped"] == 0 and rep["sitemap_dropped"] == 0 and rep["retained"] == 20


@pytest.mark.parametrize(("slug", "cap"), [("libas", 70), ("mohanlalsons", 40), ("snitch", 60)])
def test_the_store_budget_covers_sitemap_and_pages(
    monkeypatch: pytest.MonkeyPatch, slug: str, cap: int
) -> None:
    """Default overrides through ``run()``: a store with far more pages than budget stops at its cap."""
    monkeypatch.setattr(df.rf, "DomainThrottle", lambda *a, **k: _NoWait())
    domain = df.STORE_REGISTRY[slug].domain or ""
    base = _handler(list(range(1, 60)), list(range(1, PAGE * 90)), children=10)
    net = Net(lambda url: _on_domain(base(url), domain))
    summary = df.run(
        [slug], {}, http_get=net, sleep=lambda s: None,
        store_overrides=df.DEFAULT_STORE_OVERRIDES,
    )  # fmt: skip
    row = summary["stores"][0]
    assert row["budget"] == cap
    assert net.count("robots.txt") == 1 and len(net.urls) == cap  # robots.txt counts
    assert net.count("sitemap") == 11 and net.count("/products.json") == cap - 12


class _NoWait:
    min_interval = 0.0

    def set_min_interval(self, domain: str, seconds: float) -> None: ...

    def wait(self, domain: str) -> None: ...


def _on_domain(resp: rf.HttpResponse, domain: str) -> rf.HttpResponse:
    return rf.HttpResponse(resp.status, resp.headers, resp.body.replace(REC.domain or "", domain))


@pytest.mark.parametrize(
    "meta",
    [
        None,
        COMPLETE,
        {"crawl": "partial", "next_page": 3, "handles": {"h1": ["1", LM, ""]}},
        {"crawl": "sitemap", "next_page": 1, "handles": {"h1": ["1", LM, LM]}},
    ],
    ids=["none", "complete", "partial", "sitemap"],
)
def test_the_sitemap_is_read_once_and_before_anything_else(meta: dict[str, Any] | None) -> None:
    net = Net(_shop_without_product_pages(list(range(1, 31))))
    row = df.fetch_store(fetcher(net), REC, meta, 60, None)
    kinds = [u.split(f"{DOM}/", 1)[1].split("?")[0] for u in net.urls]
    assert kinds[:3] == ["robots.txt", "sitemap.xml", "sitemap_products_1.xml"]
    assert net.count("sitemap") == 2 and row["sitemap_complete"] is True


def test_a_crawl_remembers_only_listed_products(tmp_path: Path) -> None:
    """The builder adds only what is listed: anything else must be fetched again once it is."""
    row, rep = _run(tmp_path, Net(_handler([1, 2, 3], [1, 2, 3, 4])), _served(3))
    assert row["items"] == 4 and set(row["meta"]["handles"]) == {"h1", "h2", "h3"}
    assert rep["feed_only_skipped"] == 1 and rep["new"] == 0


# --- the listing of an earlier run of the day -------------------------------------------------------

DAY = NOW.replace(hour=18)


def _saved(tmp_path: Path, read_at: str, **change: Any) -> Path:
    kids = [{"path": "/s.xml", "verdict": "ok", "status": 200, "parsed": True, "handles": 2}]
    body = {"handles": {"h1": LM, "h2": LM}, "read_at": read_at, "children": kids, **change}
    (tmp_path / f"{REC.slug}__sitemap.json.gz").write_bytes(
        gzip.compress(json.dumps(body).encode())
    )
    return tmp_path


def test_a_listing_of_the_same_utc_day_is_used_and_no_sitemap_is_requested(tmp_path: Path) -> None:
    saved = df.stored_listing(_saved(tmp_path, DAY.replace(hour=1).isoformat()), REC.slug, DAY)
    net = Net(_handler([1, 2, 3], [1, 2]))
    row = df.fetch_store(fetcher(net), REC, None, 60, tmp_path, saved_listing=saved)
    assert net.count("sitemap") == 0 and row["listing_reused"] and row["sitemap_complete"]
    (feed,) = load_feeds({"stores": [row]}, tmp_path)
    assert feed.listing_reused and feed.sitemap_handles == {"h1", "h2"}
    again = json.loads(gzip.decompress((tmp_path / f"{REC.slug}__sitemap.json.gz").read_bytes()))
    assert again["read_at"] == DAY.replace(hour=1).isoformat()  # it does not get younger


@pytest.mark.parametrize(
    ("read_at", "change"),
    [
        ((DAY - timedelta(days=1)).isoformat(), {}),  # yesterday, although under 24 hours ago
        ((DAY + timedelta(minutes=1)).isoformat(), {}),
        ("not a time", {}),
        (DAY.isoformat(), {"handles": {}}),
        (DAY.isoformat(), {"handles": ["h1"]}),
        (DAY.isoformat(), {"children": []}),
    ],
)
def test_any_other_listing_is_not_used(tmp_path: Path, read_at: str, change: dict) -> None:
    assert df.stored_listing(_saved(tmp_path, read_at, **change), REC.slug, DAY) is None
    assert df.stored_listing(tmp_path / "missing", REC.slug, DAY) is None
    assert df.stored_listing(None, REC.slug, DAY) is None


def test_listing_only_reads_robots_and_the_sitemap_and_saves_no_position(tmp_path: Path) -> None:
    net = Net(_handler([1, 2, 3], [1, 2, 3]))
    row = df.fetch_store(fetcher(net), REC, COMPLETE, 60, tmp_path, listing_only=True)
    assert len(net.urls) == 3 and row["sitemap_complete"] and row["meta"] is None
    assert row["items"] == 0 and list(tmp_path.glob("*__sitemap.json.gz"))


# --- requests set aside for the samples (decision 1 of 2026-12-29) ------------------------------------


@pytest.mark.parametrize(("slug", "cap", "aside"), [("libas", 70, 13), ("sukkhi", 40, 6)])
def test_the_fetch_leaves_the_requests_the_samples_need(
    monkeypatch: pytest.MonkeyPatch, slug: str, cap: int, aside: int
) -> None:
    monkeypatch.setattr(df.rf, "DomainThrottle", lambda *a, **k: _NoWait())
    domain = df.STORE_REGISTRY[slug].domain or ""
    base = _handler(list(range(1, 60)), list(range(1, PAGE * 90)), children=10)
    net = Net(lambda url: _on_domain(base(url), domain))
    summary = df.run(
        [slug], {}, http_get=net, sleep=lambda s: None,
        store_overrides=df.DEFAULT_STORE_OVERRIDES, sample_links=df.SAMPLE_LINKS,
    )  # fmt: skip
    (row,) = summary["stores"]
    assert (row["budget"], row["reserved"], row["requests"]) == (cap, aside, cap - aside)
    assert len(net.urls) == cap - aside
    assert row["robots_txt"] == {domain: ROBOTS.body}  # the samples need not ask again
    summary = df.run(
        [slug], {}, http_get=net, sleep=lambda s: None, sample_links=df.SAMPLE_LINKS,
        store_overrides=df.DEFAULT_STORE_OVERRIDES, listing_only=True,
    )  # fmt: skip
    assert summary["stores"][0]["reserved"] == 0  # an evidence-only run takes no other sample


@pytest.mark.parametrize(
    "child",
    [
        product_sitemap({f"h{n}": LM for n in range(1, 31)})[:-9],
        product_sitemap({f"h{n}": LM for n in range(1, 31)}) + "<html></html>",
    ],
    ids=["cut off", "trailing html"],
)
def test_the_whole_document_check_also_covers_a_store_with_a_saved_position(child: str) -> None:
    """Reversed 2026-12-27: until then only stores without a position were checked."""
    net = Net(_handler([], [], answers={"sitemap_products_1.xml": rf.HttpResponse(200, {}, child)}))
    meta = {"crawl": "complete", "next_page": 1, "handles": {f"h{n}": [str(n), LM, LM] for n in range(1, 31)}}  # fmt: skip
    row = df.fetch_store(fetcher(net), REC, meta, 60, None)
    assert row["mode"] == "delta" and row["status"] == df.SITEMAP_INVALID
    assert not row.get("sitemap_complete")


def _shop_without_product_pages(listed: list[int]) -> Any:
    clean = _handler(listed, list(range(1, PAGE * 3 + 5)))

    def handler(url: str) -> rf.HttpResponse:
        if "/products/" in url:
            return OK_404
        if "/collections" in url:
            return rf.HttpResponse(200, {}, json.dumps({"collections": []}))
        return clean(url)

    return handler


def test_the_command_reserves_the_sample_requests_and_passes_the_listing_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    got: list[dict[str, Any]] = []
    monkeypatch.setattr(df, "run", lambda *a, **k: got.append(k) or {"stores": []})
    common = ["--out", str(tmp_path / "fetch.json"), "--only", "libas"]
    assert df.main(common) == 0
    assert df.main([*common, "--listing-dir", str(tmp_path), "--listing-only"]) == 0
    assert [k["sample_links"] for k in got] == [df.SAMPLE_LINKS] * 2
    assert [(k["listing_dir"], k["listing_only"]) for k in got] == [(None, False), (tmp_path, True)]
