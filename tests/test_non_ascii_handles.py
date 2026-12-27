"""Non-ASCII product handles must match between a store's sitemap and our rows.

The feed (and so the served catalogue) gives a handle as text (``blissterry™-half-zip``); the
sitemap lists the same product percent-encoded (``blissterry%E2%84%A2-half-zip``, seen on the real
stores 2026-12-20). ``EIGHT`` are the 8 served rows whose handle is not plain ASCII.
"""

from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path
from urllib.parse import quote

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
sys.path.insert(0, str(Path(__file__).parent))
import delta_fetch as df  # noqa: E402
import drop_reconcile as dr  # noqa: E402
import refresh_feed as rf  # noqa: E402
from incremental_build import load_feeds  # noqa: E402
from test_delta_fetch import (  # noqa: E402
    DOM,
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

from src.refresh import delta  # noqa: E402
from src.refresh import incremental as inc  # noqa: E402
from src.refresh import state as st  # noqa: E402

LM = "2026-12-01T00:00:00+00:00"
EIGHT = [
    ("daivik", "pure-kemp-brass-necklace-with-earrings-\u2764\ufe0f"),
    ("daivik", "premium-gold-plated-rice-pearl-jadau-brass-haram-with-earrings-\u2764\ufe0f"),
    (
        "kalpraag",
        "\U0001d414\U0001d42c\U0001d426\U0001d41a\U0001d427-"
        "\U0001d406\U0001d41a\U0001d427\U0001d422-in-kush-wine",
    ),
    (
        "kalpraag",
        "\U0001d5e5\U0001d5fc\U0001d5f0\U0001d5f8\U0001d606-\U0001d5dd\U0001d5ee\U0001d5f6"
        "\U0001d600\U0001d604\U0001d5ee\U0001d5f9-in-mughal-ivory-kurta-set",
    ),
    ("tjori", "womena-\u2122s-striped-balloon-sleeve-top"),
    ("blissclub", "blissterry\u2122-half-zip"),
    ("blissclub", "blissterry\u2122-straight-pants"),
    ("blissclub", "blissterry\u2122-joggers"),
]
HANDLES = [h for _, h in EIGHT]
IDS = [f"{s}-{i}" for i, (s, _) in enumerate(EIGHT)]


def _lower_hex(h: str) -> str:
    q = quote(h)
    return "".join(c.lower() if i and "%" in q[max(0, i - 2) : i] else c for i, c in enumerate(q))


ENCODERS = {
    "percent-encoded": quote,
    "lower-case hex": _lower_hex,
    "raw text": lambda h: h,
    "numeric references": lambda h: "".join(c if ord(c) < 128 else f"&#{ord(c)};" for c in h),
}


@pytest.mark.parametrize("encode", ENCODERS.values(), ids=ENCODERS.keys())
@pytest.mark.parametrize("handle", HANDLES, ids=IDS)
def test_each_real_handle_is_read_from_a_sitemap(handle: str, encode) -> None:  # noqa: ANN001
    assert delta.parse_product_sitemap(product_sitemap({encode(handle): LM})) == {handle: LM}


def test_the_two_unicode_forms_of_a_letter_are_one_handle() -> None:
    nfc, nfd = "caf\u00e9-kurta", unicodedata.normalize("NFD", "caf\u00e9-kurta")
    assert nfc != nfd
    assert delta.canonical_handle(nfd) == delta.canonical_handle(quote(nfd)) == nfc


@pytest.mark.parametrize(
    "loc",
    ["a%2Fb", "a%2e%2e%2Fb", "a%3Fx", "a%23b", "a%00b", "a%0D%0Ab", "a%5Cb", "a%2520b", "%FF%FE"],
)
def test_an_escape_that_could_change_the_url_or_is_not_text_stays_as_written(loc: str) -> None:
    assert delta.canonical_handle(loc) == loc
    assert delta.handle_path(delta.canonical_handle(loc)) == loc


@pytest.mark.parametrize("raw", ["a b", "a\\b", "a\u2028b", "a\u202eb", 'a"b', "a<b"])
def test_unsafe_raw_text_is_still_not_a_handle(raw: str) -> None:
    assert delta.handle_of(f"https://{DOM}/products/{raw}") is None


@pytest.mark.parametrize("handle", ["red-kurta", "A_b.c~1", *HANDLES])
def test_the_request_path_is_ascii_and_round_trips(handle: str) -> None:
    path = delta.handle_path(handle)
    assert path.isascii() and delta.canonical_handle(path) == handle
    if handle.isascii():
        assert path == handle


NEW = {
    "id": 999, "handle": "new-kurta", "title": "New Kurta", "updated_at": LM, "product_type": "Kurta",
    "body_html": "", "tags": [], "variants": [{"price": "100", "available": True}], "images": [],
}  # fmt: skip


def _base(handles: list[str]) -> st.IndexState:
    state = _prev(len(handles))
    for r, h in zip(state.rows, handles, strict=True):
        r.row["pdp_handle"] = h
        r.content_hash = st.SEED_CONTENT_HASH
    state.store_meta = {}
    return state


def _net(listed: list[str], feed: list[dict]) -> Net:
    def handler(url: str) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return ROBOTS
        if url.endswith("/sitemap.xml"):
            return rf.HttpResponse(200, {}, sitemap_index("sitemap_products_1.xml"))
        if "sitemap_products_" in url:
            return rf.HttpResponse(200, {}, product_sitemap({quote(h): LM for h in listed}))
        return rf.HttpResponse(200, {}, json.dumps({"products": feed}))

    return Net(handler)


@pytest.mark.parametrize("stored", [str, quote], ids=["stored as text", "stored encoded"])
def test_no_listed_row_is_dropped_and_an_absent_one_still_is(tmp_path: Path, stored) -> None:  # noqa: ANN001
    """Sitemap first, builder and reconciliation: the 8 real handles are listed, one row is not."""
    base = _base([*(stored(h) for h in HANDLES), "gone-kurta"])
    row = df.fetch_store(
        fetcher(_net(HANDLES, [NEW])), REC, None, 60, tmp_path, has_base_rows=True
    )  # fmt: skip
    feeds = load_feeds({"stores": [row]}, tmp_path)
    res = inc.build_incremental(feeds, base, _prepare, _Emb())
    rep = res.report["stores"][0]
    assert rep["sitemap_note"] == "applied" and rep["base_matched"] == 8
    assert rep["sitemap_dropped"] == 1
    kept = {
        delta.canonical_handle(r.row["pdp_handle"]) for r in res.state.rows if "pdp_handle" in r.row
    }
    assert kept == set(HANDLES)


@pytest.mark.parametrize("stored", [str, quote], ids=["stored as text", "stored encoded"])
def test_the_reconciliation_counts_absent_rows_the_same_way(stored) -> None:  # noqa: ANN001
    seed = [*(stored(h) for h in HANDLES), "gone-kurta", None]
    assert dr.absent_now(seed, frozenset(HANDLES)) == 1
    assert dr.absent_now(seed, frozenset(quote(h) for h in HANDLES)) == 1


def test_a_known_non_ascii_product_is_neither_new_nor_gone() -> None:
    """The saved handle map holds the feed's text; an older map may hold the encoded form."""
    meta = {
        "crawl": "complete",
        "next_page": 1,
        "handles": {
            HANDLES[5]: ["1", LM, LM],
            quote(HANDLES[6]): ["", "", LM],
            HANDLES[6]: ["2", LM, LM],
        },
    }
    net = _net(HANDLES[5:7], [])
    row = df.fetch_store(fetcher(net), REC, meta, 60, None)
    assert row["mode"] == "delta" and row["status"] == rf.OK
    assert net.count("/products/") == 0
    assert row["meta"]["handles"] == {HANDLES[5]: ["1", LM, LM], HANDLES[6]: ["2", LM, LM]}


def test_a_new_non_ascii_product_is_requested_with_an_encoded_url() -> None:
    meta = {"crawl": "complete", "next_page": 1, "handles": {"red": ["1", LM, LM]}}
    net = _net(["red", HANDLES[5]], [])
    df.fetch_store(fetcher(net), REC, meta, 60, None)
    asked = [u for u in net.urls if "/products/" in u]
    assert asked and all(u.isascii() for u in asked)
    assert asked[0] == f"https://{DOM}/products/blissterry%E2%84%A2-half-zip.js"
