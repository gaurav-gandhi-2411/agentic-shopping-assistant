"""Redirect-to-non-product rule (docs/ops/first-gated-rollout.md section 3, Dec 20 decision)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import dead_link_sample as dl  # noqa: E402
import refresh_feed as rf  # noqa: E402

HOST = "shop.example"


def _throttle() -> rf.DomainThrottle:
    clock = [0.0]

    def sleep(s: float) -> None:
        clock[0] += s

    return rf.DomainThrottle(clock=lambda: clock[0], sleep=sleep)


@pytest.mark.parametrize(
    ("path", "kind"),
    [
        ("/products/h", "product"),
        ("/collections/x/products/h", "product"),
        ("/en/products/h", "product"),
        ("/en-in/products/h", "product"),
        ("/EN-IN/products/h", "product"),
        ("/en-in/collections/x/products/h", "product"),
        ("/PRODUCTS/h", "product"),
        ("/products/h/", "product"),  # trailing slash ignored
        ("/products/h?variant=1#top", "product"),  # query and fragment ignored
        ("/products/caf%C3%A9", "product"),  # percent-encoded handle
        ("/", "homepage"),
        ("", "homepage"),
        ("/en", "homepage"),
        ("/en-in", "homepage"),
        ("/EN-IN/", "homepage"),
        ("/collections", "collection"),
        ("/collections/", "collection"),
        ("/collections/x", "collection"),
        ("/en/collections/x", "collection"),
        ("/COLLECTIONS/x", "collection"),
        ("/collections/x/products/", "collection"),  # empty handle, starts with /collections
        ("/search", "search"),
        ("/search?q=a", "search"),
        ("/en-in/search", "search"),
        ("/%73earch", "search"),  # percent-decoded once before matching
        ("/pages/x", "other"),
        ("/products/", "other"),  # empty handle
        ("/products", "other"),
        ("/products/h/extra", "other"),
        ("/eng/products/h", "other"),  # locale prefix is exactly 2 letters (or xx-yy)
        ("/en-ind/products/h", "other"),
        ("/en/en/products/h", "other"),  # only as the FIRST segment
        ("/products/en/h", "other"),
        ("/%2Fproducts/h", "other"),  # decoded once: "//products/h" is not a product path
    ],
)
def test_product_path_kind(path: str, kind: str) -> None:
    assert dl.product_path_kind(path) == kind


def _sample(url: str = f"https://{HOST}/products/old") -> list[dict[str, str]]:
    return [{"store": "s", "article_id": "1", "url": url}]


def _get_for(routes: dict[str, rf.HttpResponse]) -> Any:
    def get(url: str, headers: dict[str, str], timeout: float) -> rf.HttpResponse:
        if url.endswith("/robots.txt"):
            return rf.HttpResponse(404, {}, "")
        return routes.get(url, rf.HttpResponse(200, {}, "ok"))

    return get


def _redir(to: str) -> rf.HttpResponse:
    return rf.HttpResponse(301, {"location": to}, "")


def _row(routes: dict[str, rf.HttpResponse], url: str = f"https://{HOST}/products/old") -> dict:
    rep = dl.check(_sample(url), _get_for(routes), _throttle())
    return rep["rows"][0]


@pytest.mark.parametrize(
    ("target", "kind"),
    [
        (f"https://{HOST}/", "homepage"),
        (f"https://{HOST}/en-in", "homepage"),
        (f"https://www.{HOST}/collections/all", "collection"),
        (f"https://{HOST}/search?q=old", "search"),
        (f"https://{HOST}/pages/gone", "other"),
        ("/collections/new", "collection"),  # relative Location
    ],
)
def test_redirect_to_non_product_is_dead_with_reason_and_final_url(target: str, kind: str) -> None:
    rep = dl.check(
        _sample(), _get_for({f"https://{HOST}/products/old": _redir(target)}), _throttle()
    )
    row = rep["rows"][0]
    assert row["status"] == f"redirect_to_non_product:{kind}"
    assert row["final_url"] == urljoin(f"https://{HOST}/products/old", target)
    assert rep["dead"] == [row]
    assert rep["per_store"]["s"] == {f"redirect_to_non_product:{kind}": 1}


def test_redirect_to_another_product_or_collection_product_is_alive() -> None:
    for to in (f"https://{HOST}/products/new", f"https://{HOST}/collections/c/products/new",
               f"https://{HOST}/en-in/products/new"):
        row = _row({f"https://{HOST}/products/old": _redir(to)})
        assert row["status"] == "200"


def test_a_200_without_redirect_is_scored_as_before_even_on_a_non_product_path() -> None:
    row = _row({}, url=f"https://{HOST}/pages/x")
    assert row["status"] == "200" and "final_url" not in row
    row = _row({}, url=f"https://{HOST}/collections/x")
    assert row["status"] == "200"


def test_multi_hop_redirect_ending_on_a_collection_is_dead() -> None:
    routes = {
        f"https://{HOST}/products/old": _redir(f"https://{HOST}/products/mid"),
        f"https://{HOST}/products/mid": _redir(f"https://www.{HOST}/collections/all"),
    }
    row = _row(routes)
    assert row["status"] == "redirect_to_non_product:collection"
    assert row["final_url"] == f"https://www.{HOST}/collections/all"


def test_refused_cross_site_redirect_stays_unverifiable_not_dead() -> None:
    row = _row({f"https://{HOST}/products/old": _redir("https://evil.example/")})
    assert row["status"] == "redirect_refused"
    out = dl.evaluate({"rows": [row], "per_store": {"s": {"redirect_refused": 1}}}, 1)
    assert out["dead"] == [] and [r["reason"] for r in out["unverifiable"]] == ["redirect_refused"]


def test_a_redirect_ending_in_404_keeps_its_plain_dead_label() -> None:
    routes = {
        f"https://{HOST}/products/old": _redir(f"https://{HOST}/products/new"),
        f"https://{HOST}/products/new": rf.HttpResponse(404, {}, ""),
    }
    assert _row(routes)["status"] == "404"


def test_evaluate_counts_the_rule_in_both_rates_and_lists_reason_and_final_url() -> None:
    routes = {f"https://{HOST}/products/old": _redir(f"https://{HOST}/collections/all")}
    rep = dl.check(_sample(), _get_for(routes), _throttle())
    out = dl.evaluate(rep, 1)
    assert [r["status"] for r in out["dead"]] == ["redirect_to_non_product:collection"]
    assert out["unverifiable"] == []
    assert out["standard_rate"] == 1.0 and out["strict_rate"] == 1.0
    res = {"n_requested": 1, "seeds": [1], "resampled": False, "same_strata": True,
           "attempts": [out], "verdict": out["verdict"]}
    md = dl.gate_markdown(res)
    assert f"- redirect_to_non_product:collection https://{HOST}/products/old" in md
    assert f"https://{HOST}/collections/all" in md
    assert "redirect_to_non_product:collection" in md  # per-store table too


def test_gate_verdict_flips_to_fail_with_five_redirects_to_collection_out_of_200() -> None:
    def rows(dead_status: str) -> dict[str, Any]:
        sts = [dead_status] * 5 + ["200"] * 195
        rr = [{"store": "a", "article_id": str(i), "url": f"https://a.example/products/p{i}",
               "status": s} for i, s in enumerate(sts)]
        return {"rows": rr, "per_store": {"a": {}}}

    assert dl.evaluate(rows("200"), 1)["verdict"] == dl.PASS  # 0 dead
    out = dl.evaluate(rows("redirect_to_non_product:collection"), 1)
    assert len(out["dead"]) == 5 and out["verdict"] == dl.FAIL  # 2.5 % point estimate


def test_the_n40_smoke_path_uses_the_same_classification(tmp_path: Path) -> None:
    """The refresh workflow runs ``dead_link_sample.py check``: it must flag the rule too."""
    sample = tmp_path / "s.json"
    sample.write_text(json.dumps(_sample()), encoding="utf-8")
    out = tmp_path / "r.json"
    get = _get_for({f"https://{HOST}/products/old": _redir(f"https://{HOST}/")})
    assert dl.main(["check", "--sample", str(sample), "--out", str(out)], get=get,
                   throttle=_throttle()) == 0
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["status_counts"] == {"redirect_to_non_product:homepage": 1}
    assert [r["status"] for r in rep["dead"]] == ["redirect_to_non_product:homepage"]
