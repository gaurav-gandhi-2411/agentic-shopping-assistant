"""delta_fetch records per-child-sitemap evidence (path, http status, parsed, handle count): the
signal behind the large-drop rule's "every child sitemap returned HTTP 200 and parsed". Hermetic."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
sys.path.insert(0, str(Path(__file__).parent))
import delta_fetch as df  # noqa: E402
import refresh_feed as rf  # noqa: E402
from test_delta_fetch import REC, ROBOTS, Net, fetcher, product_sitemap, sitemap_index  # noqa: E402

LM = "2026-11-01T00:00:00+00:00"
META = {"crawl": "complete", "next_page": 1, "handles": {"h1": ["1", "", LM]}}


def _site(child2: rf.HttpResponse | None = None):
    def handler(url: str) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return ROBOTS
        if url.endswith("/sitemap.xml"):
            return rf.HttpResponse(
                200, {}, sitemap_index("sitemap_products_1.xml", "sitemap_products_2.xml")
            )
        if "sitemap_products_1.xml" in url:
            return rf.HttpResponse(200, {}, product_sitemap({"h1": LM, "h2": LM}))
        if "sitemap_products_2.xml" in url:
            return child2 or rf.HttpResponse(200, {}, product_sitemap({"h3": LM}))
        return rf.HttpResponse(404, {}, "{}")  # product pages: not under test

    return handler


def test_complete_sitemap_records_every_child_as_200_parsed_with_counts() -> None:
    row = df.fetch_store(fetcher(Net(_site())), REC, META, 80, None)
    kids = row["sitemap_children"]
    assert [(k["path"], k["status"], k["parsed"], k["handles"]) for k in kids] == [
        ("/sitemap_products_1.xml", 200, True, 2),
        ("/sitemap_products_2.xml", 200, True, 1),
    ]
    assert row["sitemap_complete"] is True


def test_a_failing_child_is_recorded_with_its_status_and_the_store_is_stopped() -> None:
    row = df.fetch_store(fetcher(Net(_site(rf.HttpResponse(503, {}, "down")))), REC, META, 80, None)
    kids = {k["path"]: k for k in row["sitemap_children"]}
    assert kids["/sitemap_products_1.xml"]["parsed"] is True
    assert kids["/sitemap_products_2.xml"]["status"] == 503
    assert kids["/sitemap_products_2.xml"]["parsed"] is False
    assert row["status"] != rf.OK and "sitemap_complete" not in row


def test_a_child_never_requested_stays_unfetched_in_the_evidence() -> None:
    """Budget of 2: robots is free, the index and child 1 use it, child 2 is never requested."""
    row = df.fetch_store(fetcher(Net(_site())), REC, META, 2, None)
    kids = {k["path"]: k for k in row["sitemap_children"]}
    assert kids["/sitemap_products_2.xml"]["status"] is None
    assert kids["/sitemap_products_2.xml"]["parsed"] is False and "sitemap_complete" not in row


def test_a_urlset_index_is_one_pseudo_child() -> None:
    def handler(url: str) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return ROBOTS
        return rf.HttpResponse(200, {}, product_sitemap({"h1": LM, "h2": LM}))  # sitemap.xml itself

    row = df.fetch_store(fetcher(Net(handler)), REC, META, 80, None)
    assert row["sitemap_children"] == [
        {"path": "/sitemap.xml", "verdict": "ok", "status": 200, "parsed": True, "handles": 2}
    ]
