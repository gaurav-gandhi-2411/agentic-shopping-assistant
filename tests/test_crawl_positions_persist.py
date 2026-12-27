"""Crawl positions travel with a published build, so a bucket-seeded run resumes where the previous
one stopped (first-gated-rollout prerequisite for the daily schedule, decision 2026-12-27).

Hermetic: the real command-line steps of ``catalogue-refresh.yml`` run one after the other (fetch,
build, export, manifest, publish, seed) against a fake shop and a ``LocalBuildStore``."""

from __future__ import annotations

import gzip
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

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

SLUG = "voylla"
DOM = STORE_REGISTRY[SLUG].domain
PAGE = 10
TOTAL = 45  # five feed pages
LM = "2026-12-01T00:00:00+00:00"
START = datetime(2026, 12, 28, 2, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def small_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rf, "FEED_PAGE_SIZE", PAGE)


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
                f"<url><loc>https://{DOM}/products/p{n}</loc><lastmod>{LM}</lastmod></url>"
                for n in range(1, TOTAL + 1)
            )
            return rf.HttpResponse(200, {}, f"<urlset>{body}</urlset>")
        page = int(url.rsplit("page=", 1)[1])
        ids = range((page - 1) * PAGE + 1, min(page * PAGE, TOTAL) + 1)
        return rf.HttpResponse(200, {}, json.dumps({"products": [_product(n) for n in ids]}))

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
    first, row1, _ = _refresh(tmp_path, bucket, 0, budget=2)
    assert first.pages == [1, 2] and row1["meta"]["next_page"] == 3

    second, row2, _ = _refresh(tmp_path, bucket, 1, budget=2)
    assert second.pages == [3, 4]  # not 1, 2
    assert row2["meta"]["next_page"] == 5 and len(row2["meta"]["handles"]) == 40

    third, row3, _ = _refresh(tmp_path, bucket, 2, budget=2)
    assert third.pages == [5] and row3["meta"]["crawl"] == "complete"
    _, state = _seed(bucket, tmp_path / "check")
    assert sorted(int(r.article_id) for r in state.rows) == list(range(1, TOTAL + 1))

    fourth, row4, _ = _refresh(tmp_path, bucket, 3, budget=5)
    assert row4["mode"] == "delta" and fourth.pages == []  # finished: only the sitemap is read


def test_without_the_positions_file_the_store_starts_again_safely(tmp_path: Path) -> None:
    """The control for the test above, and the behaviour for a build made before this change."""
    bucket = tmp_path / "bucket"
    _, _, build = _refresh(tmp_path, bucket, 0, budget=2)
    (bucket / "builds" / build / st.CRAWL_STATE_FILE).unlink()
    record, state = _seed(bucket, tmp_path / "a")
    assert state.store_meta == {} and "missing" in record["crawl_positions"]
    shop, row, _ = _refresh(tmp_path, bucket, 1, budget=4)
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
    _, _, build = _refresh(tmp_path, bucket, 0, budget=2)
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
    _, _, build = _refresh(tmp_path, bucket, 0, budget=2)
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
    _, _, build = _refresh(tmp_path, bucket, 0, budget=2)
    names = {f.name for f in load_manifest(bucket / "builds" / build).files}
    assert (bucket / "builds" / build / st.CRAWL_STATE_FILE).is_file()
    assert st.CRAWL_STATE_FILE not in names and names <= ALLOWED_FILES
