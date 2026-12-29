"""Crawl positions travel with a published build, so a bucket-seeded run resumes where the previous
one stopped (first-gated-rollout prerequisite for the daily schedule, decision 2026-12-27).

Hermetic: the real command-line steps of ``catalogue-refresh.yml`` run one after the other (fetch,
build, export, manifest, publish, seed) against a fake shop and a ``LocalBuildStore``."""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote, unquote

import pytest

pytest.importorskip("faiss")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import delta_fetch as df  # noqa: E402
import incremental_build as ib  # noqa: E402
import make_build_manifest as mbm  # noqa: E402
import refresh_feed as rf  # noqa: E402
import refresh_store as rs  # noqa: E402
import seed_from_bucket as sfb  # noqa: E402
import state_to_build_dir as sb  # noqa: E402

from src.config.store_registry import STORE_REGISTRY  # noqa: E402
from src.refresh import state as st  # noqa: E402
from src.retrieval.build_manifest import load_manifest, write_manifest  # noqa: E402
from src.retrieval.pinned_build import ALLOWED_FILES  # noqa: E402
from tests.test_state_to_build_dir import _state  # noqa: E402

SLUG = "voylla"
DOM = STORE_REGISTRY[SLUG].domain
PAGE = 10
TOTAL = 45  # five feed pages
LM = "2026-12-01T00:00:00+00:00"
START = datetime(2026, 12, 28, 2, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def small_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rf, "FEED_PAGE_SIZE", PAGE)
    # the shop is fake: no real seconds between its requests
    monkeypatch.setattr(rf.DomainThrottle, "wait", lambda self, domain: None)


def _product(n: int) -> dict:
    return {
        "id": n,
        "title": f"Gold Tone Necklace {n}",
        "handle": f"p{n}",
        "product_type": "Necklace",
        "vendor": "V",
        "tags": ["jewellery"],
        "updated_at": LM,
        "body_html": "<p>Necklace in gold tone</p>",
        "variants": [{"price": "799.00", "available": True}],
        "images": [{"src": f"https://cdn.example/{n}.jpg"}],
    }


class Shop:
    """The fake store; records every URL."""

    # number -> handle as the feed writes it; every other product is ``p<number>``
    names: dict[int, str] = {}

    def __init__(self) -> None:
        self.urls: list[str] = []

    def __call__(self, url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        self.urls.append(url)
        if url.endswith("/robots.txt"):
            return rf.HttpResponse(200, {}, "User-agent: *\nAllow: /\n")
        if url.endswith("/sitemap.xml"):
            loc = f"<loc>https://{DOM}/sitemap_products_1.xml</loc>"
            return rf.HttpResponse(
                200, {}, f"<sitemapindex><sitemap>{loc}</sitemap></sitemapindex>"
            )
        if "sitemap_products_" in url:
            body = "".join(
                f"<url><loc>https://{DOM}/products/{quote(self.names.get(n, f'p{n}'))}</loc><lastmod>{LM}</lastmod></url>"
                for n in range(1, TOTAL + 1)
            )
            return rf.HttpResponse(200, {}, f"<urlset>{body}</urlset>")
        if "/products/" in url:
            handle = unquote(url.rsplit("/", 1)[1].rsplit(".", 1)[0])
            n = next(k for k, v in self.names.items() if v == handle)
            one = {**_product(n), "handle": handle}
            return rf.HttpResponse(200, {}, json.dumps(one))
        page = int(url.rsplit("page=", 1)[1])
        ids = range((page - 1) * PAGE + 1, min(page * PAGE, TOTAL) + 1)
        return rf.HttpResponse(
            200,
            {},
            json.dumps(
                {"products": [{**_product(n), "handle": self.names.get(n, f"p{n}")} for n in ids]}
            ),
        )

    @property
    def pages(self) -> list[int]:
        return [int(u.rsplit("page=", 1)[1]) for u in self.urls if "/products.json" in u]


def _refresh(tmp: Path, bucket: Path, day: int, budget: int) -> tuple[Shop, dict, str]:
    """One whole scheduled run: seed from the bucket, fetch, build, export, publish."""
    d = tmp / f"run{day}"
    d.mkdir()
    prev = d / "prev.npz"
    seeded = rs.LocalBuildStore(bucket).list_build_ids()
    if seeded:
        args = ["--local-store", str(bucket), "--work-dir", str(d / "dl"), "--out", str(prev)]
        assert sfb.main(args) == 0
    meta = st.read_any_store_meta(prev) if seeded else {}
    rows = st.read_stores_with_rows(prev) if seeded else frozenset()
    shop = Shop()
    raw = d / "raw"
    raw.mkdir()
    summary = df.run(
        [SLUG], meta, raw, shop, requests_per_store=budget, sleep=lambda s: None, stores_with_rows=rows
    )  # fmt: skip
    (d / "fetch.json").write_text(json.dumps(summary), encoding="utf-8")
    args = ["--fetch-summary", str(d / "fetch.json"), "--raw-dir", str(raw)]
    args += ["--state-out", str(d / "s.npz"), "--report-json", str(d / "r.json")]
    args += ["--report-md", str(d / "r.md"), "--embedder", "fake"]
    assert ib.main(args + (["--state-in", str(prev)] if seeded else [])) == 0
    assert sb.main(["--state", str(d / "s.npz"), "--out-dir", str(d / "build")]) == 0
    built = START + timedelta(days=day)
    build_id = built.strftime("%Y%m%dT%H%M%SZ")
    manifest = mbm.make_manifest(
        d / "build", build_id=build_id, git_sha="deadbeef", built_at=built, previous=None
    )
    write_manifest(d / "build", manifest)
    rs.LocalBuildStore(bucket).create_build(d / "build", build_id)
    return shop, summary["stores"][0], build_id


def _seed(bucket: Path, tmp: Path) -> tuple[dict, st.IndexState]:
    return sfb.seed_with_fallback(rs.ReadOnlyStore(rs.LocalBuildStore(bucket)), tmp)


def test_two_consecutive_runs_the_second_resumes_instead_of_restarting(tmp_path: Path) -> None:
    bucket = tmp_path / "bucket"
    first, row1, _ = _refresh(tmp_path, bucket, 0, budget=1 + 2)
    assert first.pages == [1, 2] and row1["meta"]["next_page"] == 3

    second, row2, _ = _refresh(tmp_path, bucket, 1, budget=1 + 2)
    assert second.pages == [3, 4]  # not 1, 2
    assert row2["meta"]["next_page"] == 5 and len(row2["meta"]["handles"]) == 40

    third, row3, _ = _refresh(tmp_path, bucket, 2, budget=1 + 2)
    assert third.pages == [5] and row3["meta"]["crawl"] == "complete"
    _, state = _seed(bucket, tmp_path / "check")
    assert sorted(int(r.article_id) for r in state.rows) == list(range(1, TOTAL + 1))

    fourth, row4, _ = _refresh(tmp_path, bucket, 3, budget=1 + 5)
    assert row4["mode"] == "delta" and fourth.pages == []  # finished: only the sitemap is read


def test_without_the_positions_file_the_store_starts_again_safely(tmp_path: Path) -> None:
    """The control for the test above, and the behaviour for a build made before this change."""
    bucket = tmp_path / "bucket"
    _, _, build = _refresh(tmp_path, bucket, 0, budget=1 + 2)
    (bucket / "builds" / build / st.CRAWL_STATE_FILE).unlink()
    record, state = _seed(bucket, tmp_path / "a")
    assert state.store_meta == {} and "missing" in record["crawl_positions"]
    shop, row, _ = _refresh(tmp_path, bucket, 1, budget=1 + 4)
    assert row["mode"] == "sitemap+crawl" and shop.pages == [1, 2]


def _rewrite(path: Path, **change: object) -> None:
    payload = json.loads(gzip.decompress(path.read_bytes()))
    path.write_bytes(gzip.compress(json.dumps({**payload, **change}).encode("utf-8")))


@pytest.mark.parametrize(
    "damage",
    ["not gzip", "cut off", "other catalogue", "edited positions", "other version", "bad shape"],
)
def test_a_damaged_or_foreign_positions_file_is_ignored_with_a_reason(
    tmp_path: Path, damage: str, capsys: pytest.CaptureFixture[str]
) -> None:
    bucket = tmp_path / "bucket"
    _, _, build = _refresh(tmp_path, bucket, 0, budget=1 + 2)
    path = bucket / "builds" / build / st.CRAWL_STATE_FILE
    if damage == "not gzip":
        path.write_bytes(b"hello")
    elif damage == "cut off":
        path.write_bytes(path.read_bytes()[:-20])
    elif damage == "other catalogue":
        _rewrite(path, catalogue_sha256="0" * 64)
    elif damage == "edited positions":
        meta = {SLUG: {"crawl": "complete", "next_page": 1, "handles": {"x": ["1", "", ""]}}}
        _rewrite(path, stores=meta)
    elif damage == "other version":
        _rewrite(path, version=99)
    else:
        path.unlink()
        st.write_crawl_state(
            {SLUG: {"crawl": "partial", "next_page": "three", "handles": {}}},
            path.with_name("catalogue.parquet"),
            path,
        )
    record, state = _seed(bucket, tmp_path / "b")
    assert state.store_meta == {} and len(state.rows) == 20  # rows are seeded either way
    assert record["crawl_positions"].startswith("ignored")
    args = ["--local-store", str(bucket), "--work-dir", str(tmp_path / "c")]
    assert sfb.main([*args, "--out", str(tmp_path / "seed" / "s.npz")]) == 0
    assert "::warning::" in capsys.readouterr().out


def test_only_public_stores_with_rows_get_a_position(tmp_path: Path) -> None:
    bucket = tmp_path / "bucket"
    _, _, build = _refresh(tmp_path, bucket, 0, budget=1 + 2)
    folder = bucket / "builds" / build
    good = {"crawl": "partial", "next_page": 3, "handles": {}}
    (folder / st.CRAWL_STATE_FILE).unlink()
    st.write_crawl_state(
        {SLUG: good, "myntra": good, "libas": good},  # hidden store; public store without rows
        folder / "catalogue.parquet",
        folder / st.CRAWL_STATE_FILE,
    )
    _, state = _seed(bucket, tmp_path / "d")
    assert state.store_meta == {SLUG: good}


def test_the_serving_loader_never_sees_the_file(tmp_path: Path) -> None:
    """It is not in the manifest: the API refuses a build that lists a file it does not know."""
    bucket = tmp_path / "bucket"
    _, _, build = _refresh(tmp_path, bucket, 0, budget=1 + 2)
    names = {f.name for f in load_manifest(bucket / "builds" / build).files}
    assert (bucket / "builds" / build / st.CRAWL_STATE_FILE).is_file()
    assert st.CRAWL_STATE_FILE not in names and names <= ALLOWED_FILES


def test_non_ascii_products_survive_the_runs_after_the_crawl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The feed writes the handle as text, the sitemap percent-encoded. Read as two products, the
    second run drops the row while the saved position still calls it known, so it never returns."""
    names = {4: "necklace-\u2764\ufe0f", 17: "womena-\u2122s-top", 40: "caf\u00e9-set"}
    monkeypatch.setattr(Shop, "names", names)
    bucket = tmp_path / "bucket"
    for day in range(4):
        _refresh(tmp_path, bucket, day, budget=9)
    _, state = _seed(bucket, tmp_path / "check")
    assert sorted(int(r.article_id) for r in state.rows) == list(range(1, TOTAL + 1))


HANDLES = {"h1": ["1", LM, LM], "h2": ["2", "", ""]}
COLL = {
    "names": ["a", "b"],
    "counts": {"a": 3},
    "disc_done": True,
    "disc_page": 2,
    "idx": 1,
    "page": 4,
    "yields": [5, 0],
    "cur_added": 1,
}
COLL_POS = {"crawl": "collections", "via": "collections", "next_page": 1}
KINDS = {
    "partial": {"crawl": "partial", "next_page": 3},
    "complete": {"crawl": "complete", "next_page": 6},
    "page mode": {"crawl": "complete", "next_page": 1, "page_mode": True, "page_next": 4},
    "sitemap": {"crawl": "sitemap", "next_page": 1, "coll_done": False, "coll": COLL},
    "collections": {"crawl": "collections", "via": "collections", "next_page": 1, "coll": COLL},
    "collections done": {"crawl": "complete", "via": "collections", "next_page": 1},
    "cursor past the last": {**COLL_POS, "coll": {**COLL, "idx": 2, "page": 1}},
    "nothing discovered yet": {**COLL_POS, "coll": {**COLL, "names": [], "idx": 0}},
    "no collection cursor": {"crawl": "sitemap", "next_page": 1, "coll": None},
}


def _round_trip(tmp_path: Path, stores: dict) -> tuple[dict, list[str]]:
    catalogue, path = tmp_path / "catalogue.parquet", tmp_path / st.CRAWL_STATE_FILE
    catalogue.write_bytes(b"rows")
    st.write_crawl_state(stores, catalogue, path)
    return st.parse_crawl_state(path.read_bytes(), hashlib.sha256(b"rows").hexdigest())


@pytest.mark.parametrize("kind", KINDS)
def test_every_kind_of_position_comes_back_unchanged(tmp_path: Path, kind: str) -> None:
    stores = {SLUG: {**KINDS[kind], "handles": HANDLES}}
    assert _round_trip(tmp_path, stores) == (stores, [])


OK = {"crawl": "partial", "next_page": 3, "handles": HANDLES}
BAD = {
    "not a dict": [1],
    "no kind": {"next_page": 3, "handles": {}},
    "unknown kind": {**OK, "crawl": "done"},
    "kind is a list": {**OK, "crawl": []},
    "page 0": {**OK, "next_page": 0},
    "page true": {**OK, "next_page": True},
    "page out of range": {**OK, "next_page": 10**9},
    "handles is a list": {**OK, "handles": ["h1"]},
    "handle entry is text": {**OK, "handles": {"h1": "123"}},
    "handle entry too short": {**OK, "handles": {"h1": ["1"]}},
    "handle entry with a number": {**OK, "handles": {"h1": [1, LM, LM]}},
    "page_next is text": {**OK, "page_next": "x"},
    "page_next negative": {**OK, "page_next": -3},
    "page_next out of range": {**OK, "page_next": 10**9},
    "coll is text": {**OK, "coll": "abc"},
    "coll idx is text": {**OK, "coll": {**COLL, "idx": "z"}},
    "coll idx negative": {**OK, "coll": {**COLL, "idx": -9}},
    "coll idx past the end": {**OK, "coll": {**COLL, "idx": 3}},
    "coll names is a number": {**OK, "coll": {**COLL, "names": 7}},
    "coll counts is a list": {**OK, "coll": {**COLL, "counts": [1]}},
    "coll yields holds text": {**OK, "coll": {**COLL, "yields": ["x"]}},
    "coll page 0": {**OK, "coll": {**COLL, "page": 0}},
    "coll disc_page 0": {**OK, "coll": {**COLL, "disc_page": 0}},
    "coll cur_added is text": {**OK, "coll": {**COLL, "cur_added": "x"}},
    "coll counts holds text": {**OK, "coll": {**COLL, "counts": {"a": "x"}}},
    "coll counts negative": {**OK, "coll": {**COLL, "counts": {"a": -1}}},
    "coll name is a number": {**OK, "coll": {**COLL, "names": ["a", 7]}},
    "coll name is not a handle": {**OK, "coll": {**COLL, "names": ["a", "\ud800"]}},
    "handle entry too long": {**OK, "handles": {"h1": ["1", LM, LM, LM]}},
}


@pytest.mark.parametrize("case", BAD)
def test_a_position_the_fetch_could_not_use_is_refused_not_a_crash(
    tmp_path: Path, case: str
) -> None:
    # only the damaged store loses its position
    assert _round_trip(tmp_path, {"libas": OK, SLUG: BAD[case]}) == ({"libas": OK}, [SLUG])


@pytest.mark.parametrize(
    "text",
    ["[" * 200_000, "[]", "7", '{"version": 1}', '{"version": 1, "stores": {', "\u0000"],
    ids=["deep nesting", "a list", "a number", "missing keys", "cut off", "not json"],
)
def test_unreadable_json_is_refused_not_a_crash(text: str) -> None:
    with pytest.raises(st.StateError, match="unreadable"):
        st.parse_crawl_state(gzip.compress(text.encode()), "x")


def test_damaged_compressed_data_and_a_huge_file_are_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    good = bytearray(gzip.compress(bytes(range(256)) * 40, mtime=0))
    good[20:40] = b"\xff" * 20  # the header is intact, the deflate stream is not
    with pytest.raises(st.StateError, match="unreadable"):
        st.parse_crawl_state(bytes(good), "x")
    monkeypatch.setattr(st, "MAX_CRAWL_STATE_CHARS", 1000)
    with pytest.raises(st.StateError, match="too large"):
        st.parse_crawl_state(gzip.compress(b" " * 1001), "x")


@pytest.mark.parametrize("error", [rs.StoreError("too big"), TimeoutError("slow")])
def test_a_download_problem_never_stops_the_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    bucket = tmp_path / "bucket"
    _refresh(tmp_path, bucket, 0, budget=1 + 2)
    real = rs.LocalBuildStore.read_object

    def read_object(self: rs.LocalBuildStore, build_id: str, name: str, max_bytes: int) -> bytes:
        if name == st.CRAWL_STATE_FILE:
            raise error
        return real(self, build_id, name, max_bytes)

    monkeypatch.setattr(rs.LocalBuildStore, "read_object", read_object)
    record, state = _seed(bucket, tmp_path / "e")
    assert len(state.rows) == 20 and state.store_meta == {}
    assert record["crawl_positions"].startswith("ignored")


def test_a_missing_positions_file_is_a_visible_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bucket = tmp_path / "bucket"
    _, _, build = _refresh(tmp_path, bucket, 0, budget=1 + 2)
    (bucket / "builds" / build / st.CRAWL_STATE_FILE).unlink()
    args = ["--local-store", str(bucket), "--work-dir", str(tmp_path / "f")]
    assert sfb.main([*args, "--out", str(tmp_path / "seed.npz")]) == 0
    assert "::warning::crawl positions: missing" in capsys.readouterr().out


def test_the_plain_seed_function_restores_positions_too(tmp_path: Path) -> None:
    bucket = tmp_path / "bucket"
    _refresh(tmp_path, bucket, 0, budget=1 + 2)
    _, state = sfb.seed_from_store(rs.LocalBuildStore(bucket), tmp_path / "g")
    assert state.store_meta[SLUG]["next_page"] == 3


def test_one_damaged_store_does_not_cost_the_others_their_position(tmp_path: Path) -> None:
    bucket = tmp_path / "bucket"
    d = tmp_path / "src"
    sb.export_build_dir(_state({"libas": 4, SLUG: 3}), d)
    (d / st.CRAWL_STATE_FILE).unlink()
    st.write_crawl_state(
        {"libas": OK, SLUG: BAD["coll counts negative"]},
        d / "catalogue.parquet",
        d / st.CRAWL_STATE_FILE,
    )
    build_id = START.strftime("%Y%m%dT%H%M%SZ")
    manifest = mbm.make_manifest(
        d, build_id=build_id, git_sha="deadbeef", built_at=START, previous=None
    )
    write_manifest(d, manifest)
    rs.LocalBuildStore(bucket).create_build(d, build_id)
    record, state = _seed(bucket, tmp_path / "h")
    assert state.store_meta == {"libas": OK} and len(state.rows) == 7
    said = record["crawl_positions"]
    assert said.startswith("ignored") and SLUG in said and "restored for 1 of 2" in said


@pytest.mark.parametrize("count", [-1, 1e999, None, "many", True, 2.9])
def test_an_odd_collection_count_is_never_saved(tmp_path: Path, count: object) -> None:
    """``products_count`` is the store's own number; discovery stops here with the cursor saved."""
    page = [{"handle": f"c{n}", "products_count": 5} for n in range(PAGE)]
    page[3]["products_count"] = count

    def get(url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return rf.HttpResponse(200, {}, "User-agent: *\nAllow: /\n")
        if url.endswith("/sitemap.xml"):  # valid, lists nothing: the collections are used
            return rf.HttpResponse(200, {}, "<sitemapindex></sitemapindex>")
        return rf.HttpResponse(200, {}, json.dumps({"collections": page}))

    position = {"crawl": "collections", "via": "collections", "next_page": 1, "handles": HANDLES}
    summary = df.run(
        [SLUG],
        {SLUG: position},
        None,
        get,
        requests_per_store=5,
        sleep=lambda s: None,
    )
    meta = summary["stores"][0]["meta"]
    assert set(meta["coll"]["counts"]) == {f"c{n}" for n in range(PAGE)}
    assert _round_trip(tmp_path, {SLUG: meta}) == ({SLUG: meta}, [])


def test_a_fetch_state_from_before_canonical_handles_is_refused(tmp_path: Path) -> None:
    """Continued with ``prev_run_id`` it would carry handles in the sitemap's percent-encoded form."""
    path = tmp_path / "fetch-state.json.gz"
    path.write_bytes(gzip.compress(json.dumps({"version": 1, "stores": {SLUG: OK}}).encode()))
    with pytest.raises(st.StateError, match="unsupported fetch-state version 1"):
        st.read_fetch_state(path)
    st.write_fetch_state({SLUG: OK}, path)
    assert st.read_fetch_state(path) == {SLUG: OK}
