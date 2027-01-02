"""src/refresh/unlisted.py: what becomes of held rows that the sitemap does not list (section 5.7). Pure, hermetic."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from src.refresh import dead_links as dead
from src.refresh import drop_rule as rule
from src.refresh import unlisted as ul

NOW = datetime(2027, 1, 2, 6, 0, tzinfo=timezone.utc)
ISO = NOW.isoformat()
LISTED = frozenset({"new-a", "new-b", "keep"})


def _ago(**kw: float) -> str:
    return (NOW - timedelta(**kw)).isoformat()


def _link(aid: str, outcome: str = "", at: str | None = None, tries: int = 0, new: str = "") -> dict[str, Any]:
    return {
        "article_id": aid, "handle": f"h{aid}", "status": "200" if outcome else "", "tries": tries,
        "at": (at or ISO) if outcome else "", "outcome": outcome, "new_handle": new,
    }  # fmt: skip


def _ids(n: int) -> set[str]:
    return {str(i) for i in range(1, n + 1)}


def _sample(cands: set[str], outcomes: list[str], mixed: str = "") -> dict[str, Any]:
    """A sample whose first links, in the seeded order, have ``outcomes`` ("" = never asked)."""
    order = ul.in_order(sorted(cands))
    links = [
        _link(a, o, tries=2 if o == ul.UNVERIFIABLE else 1, new="new-x" if o == ul.RENAME else "")
        for a, o in zip(order, outcomes, strict=False)
        if o
    ]
    return {"rule": "5.7", "candidates": sorted(cands), "mixed": mixed, "links": links}


# --- which rows are candidates ---------------------------------------------------------------------


def _resolve(held: dict[str, str], entry: dict[str, Any] | None = None, fetched: dict | None = None) -> ul.Unlisted:
    return ul.resolve(held, LISTED, fetched or {}, entry or {}, NOW)


def _feed(seen: dict[str, list[Any]]) -> dict[str, Any]:
    return {"feed": {"next_page": 3, "started": ISO, "done": ISO, "seen": seen}}


def test_a_row_the_feed_shows_under_a_listed_handle_is_renamed_not_a_candidate() -> None:
    held = {"1": "old-a", "2": "old-b", "3": "keep"}
    got = _resolve(held, _feed({"1": ["new-a", True, ISO]}))
    assert got.renamed == {"1": "new-a"} and got.candidates == {"2"}  # "3" is listed: not even unlisted


def test_a_feed_entry_older_than_seven_days_does_not_resolve_a_rename() -> None:
    held = {"1": "old-a", "2": "old-b"}
    got = _resolve(held, _feed({"1": ["new-a", True, _ago(days=7)], "2": ["new-b", True, _ago(days=7, seconds=1)]}))
    assert got.renamed == {"1": "new-a"} and got.candidates == {"2"}


def test_a_feed_handle_that_the_sitemap_does_not_list_resolves_nothing() -> None:
    assert _resolve({"1": "old-a"}, _feed({"1": ["feed-only", True, ISO]})).candidates == {"1"}


def test_this_runs_fetched_products_win_over_what_an_earlier_run_saw() -> None:
    got = _resolve({"1": "old-a"}, _feed({"1": ["elsewhere", True, ISO]}), {"1": ("new-a", True)})
    assert got.renamed == {"1": "new-a"}


def test_a_candidate_the_feed_shows_sold_out_goes_to_the_sold_out_rule() -> None:
    got = _resolve({"1": "old-a", "2": "old-b"}, _feed({"1": ["feed-only", False, ISO]}))
    assert got.sold_out == {"1"} and got.candidates == {"2"}


def test_a_row_verified_as_live_is_no_candidate_for_thirty_days() -> None:
    entry = {"kept": {"1": _ago(days=30), "2": _ago(days=30, seconds=1)}}
    got = _resolve({"1": "old-a", "2": "old-b"}, entry)
    assert got.kept == {"1"} and got.candidates == {"2"}


def test_a_late_rename_found_by_a_sample_resolves_the_row() -> None:
    sample = _sample({"1", "2"}, [ul.RENAME])
    (first,) = sample["links"]
    got = _resolve({first["article_id"]: "old", "other": "old-b"}, {"sample": sample})
    assert got.renamed == {} and got.candidates == {first["article_id"], "other"}  # "new-x": not listed
    sample["links"][0]["new_handle"] = "new-a"
    got = _resolve({first["article_id"]: "old", "other": "old-b"}, {"sample": sample})
    assert got.renamed == {first["article_id"]: "new-a"} and got.candidates == {"other"}


def test_a_row_without_a_handle_is_left_alone() -> None:
    assert _resolve({"1": ""}).candidates == set()


# --- one link ------------------------------------------------------------------------------------------

HELD = "old-a"


def _answer(status: str = "200", stock: str = dead.IN_STOCK, product: str = "7") -> dict[str, Any]:
    return {"status": status, "stock": stock, "product_id": product, "article_id": "7"}


@pytest.mark.parametrize(
    ("row", "final", "expected"),
    [
        (_answer("404"), "old-a", (ul.REMOVABLE, "")),
        (_answer("410"), "old-a", (ul.REMOVABLE, "")),
        (_answer("redirect_to_non_product:collection"), "", (ul.REMOVABLE, "")),
        (_answer(product="9"), "other", (ul.REMOVABLE, "")),  # redirect to a product with a different id
        (_answer(stock=dead.SOLD_OUT), "old-a", (ul.REMOVABLE, "")),  # live page of the held product, sold out
        (_answer(), "old-a", (ul.KEEP, "")),
        (_answer(), "new-a", (ul.RENAME, "new-a")),  # the held product under an address the sitemap lists
        (_answer(stock=dead.SOLD_OUT), "new-a", (ul.RENAME, "new-a")),
        (_answer(), "unlisted-new", (ul.KEEP, "")),  # redirect to the held product, address not listed
        (_answer(stock=dead.SOLD_OUT), "unlisted-new", (ul.REMOVABLE, "")),
        (_answer(product=""), "unlisted-new", (ul.UNVERIFIABLE, "")),  # id unreadable, via a redirect
        (_answer(product=""), "old-a", (ul.KEEP, "")),  # id unreadable, no redirect: the held product's page
        (_answer(product="9"), "old-a", (ul.UNVERIFIABLE, "")),  # no redirect, but it names another product
        (_answer(stock=dead.STOCK_UNKNOWN), "old-a", (ul.UNVERIFIABLE, "")),  # page does not say its stock
        (_answer(stock=dead.STOCK_UNKNOWN), "new-a", (ul.RENAME, "new-a")),  # a rename needs no stock
        (_answer("429"), "old-a", (ul.UNVERIFIABLE, "")),
        (_answer("network_error"), "old-a", (ul.UNVERIFIABLE, "")),
        (_answer("redirect_refused"), "old-a", (ul.UNVERIFIABLE, "")),
        (_answer("500"), "old-a", (ul.UNVERIFIABLE, "")),
    ],
)
def test_the_outcome_of_a_sampled_link(row: dict[str, Any], final: str, expected: tuple[str, str]) -> None:
    assert ul.link_outcome(row, HELD, final, LISTED, {}) == expected


def test_the_feed_names_the_product_when_the_page_does_not() -> None:
    row = _answer(product="")
    assert ul.link_outcome(row, HELD, "new-a", LISTED, {"new-a": "7"}) == (ul.RENAME, "new-a")
    assert ul.link_outcome(row, HELD, "new-a", LISTED, {"new-a": "9"}) == (ul.REMOVABLE, "")


# --- the result of a sample ---------------------------------------------------------------------------


def test_thirty_six_of_forty_removable_lets_the_candidates_drop() -> None:
    cands = _ids(60)
    outcomes = [ul.REMOVABLE] * 36 + [ul.KEEP] * 2 + [ul.UNVERIFIABLE] * 2
    assert ul.verdict(_sample(cands, outcomes), cands, NOW) == rule.PASSED


def test_thirty_six_of_forty_keep_keeps_them() -> None:
    cands = _ids(60)
    outcomes = [ul.KEEP] * 36 + [ul.REMOVABLE] * 4
    assert ul.verdict(_sample(cands, outcomes), cands, NOW) == ul.KEPT


def test_a_sample_in_between_is_mixed() -> None:
    cands = _ids(60)
    outcomes = [ul.REMOVABLE] * 35 + [ul.KEEP] * 5
    assert ul.verdict(_sample(cands, outcomes), cands, NOW) == ul.MIXED


def test_a_sample_is_mixed_as_soon_as_neither_result_can_be_reached() -> None:
    cands = _ids(60)
    assert ul.verdict(_sample(cands, [ul.REMOVABLE] * 5 + [ul.KEEP] * 5), cands, NOW) == ul.MIXED
    assert ul.verdict(_sample(cands, [ul.REMOVABLE] * 5 + [ul.KEEP] * 4), cands, NOW) == rule.OPEN  # 31 left: 36 possible


def test_an_unverifiable_link_with_its_retry_left_is_still_open_and_after_it_counts_against() -> None:
    cands = _ids(60)
    s = _sample(cands, [ul.REMOVABLE] * 36 + [ul.REMOVABLE] * 3 + [ul.UNVERIFIABLE])
    assert ul.verdict(s, cands, NOW) == rule.PASSED  # 39 removable, one unresolved after the retry
    s["links"][-1]["tries"] = 1
    assert ul.is_open(s["links"][-1]) and ul.verdict(s, cands, NOW) == rule.OPEN


def test_four_unverifiable_after_their_retry_still_allow_a_drop_but_five_do_not() -> None:
    cands = _ids(60)
    assert ul.verdict(_sample(cands, [ul.REMOVABLE] * 36 + [ul.UNVERIFIABLE] * 4), cands, NOW) == rule.PASSED
    assert ul.verdict(_sample(cands, [ul.REMOVABLE] * 35 + [ul.UNVERIFIABLE] * 5), cands, NOW) == ul.MIXED


@pytest.mark.parametrize(("n", "need"), [(8, 8), (9, 9), (10, 9), (21, 19), (39, 36), (40, 36), (400, 36)])
def test_with_fewer_than_forty_candidates_ninety_percent_of_all_rounded_up(n: int, need: int) -> None:
    cands = _ids(n)
    size = min(n, 40)
    assert ul.verdict(_sample(cands, [ul.REMOVABLE] * need + [ul.KEEP] * (size - need)), cands, NOW) == rule.PASSED
    if need > 1 and size > need:
        mixed = _sample(cands, [ul.REMOVABLE] * (need - 1) + [ul.KEEP] * (size - need + 1))
        assert ul.verdict(mixed, cands, NOW) == ul.MIXED
    keep = _sample(cands, [ul.KEEP] * need + [ul.REMOVABLE] * (size - need))
    assert ul.verdict(keep, cands, NOW) == ul.KEPT  # the same 90% reading for a keep result


def test_a_late_rename_leaves_the_sample_and_the_next_candidate_takes_its_place() -> None:
    cands = _ids(50)
    order = ul.in_order(sorted(cands))
    plain = _sample(cands, [ul.REMOVABLE] * 40)
    assert ul.drawn(plain, cands) == order[:40]
    renamed = _sample(cands, [ul.RENAME] + [ul.REMOVABLE] * 40)
    got = ul.drawn(renamed, cands)
    assert got == order[1:41] and order[0] not in got and len(got) == 40
    assert ul.to_ask(renamed, cands) == []  # all asked: nothing is left to ask


def test_the_sample_that_passed_but_found_a_rename_late_does_not_drop_the_rest_as_a_block() -> None:
    cands = _ids(50)
    s = _sample(cands, [ul.RENAME] + [ul.REMOVABLE] * 40)
    assert ul.verdict(s, cands, NOW) == ul.MIXED


def test_a_sampled_row_the_sitemap_lists_again_counts_for_neither_result() -> None:
    cands = _ids(60)
    s = _sample(cands, [ul.REMOVABLE] * 35 + [ul.LEFT] * 5)
    assert ul.verdict(s, cands, NOW) == ul.MIXED


def test_a_sample_expires_seven_days_after_its_oldest_answer() -> None:
    cands = _ids(60)
    s = _sample(cands, [ul.REMOVABLE] * 40)
    s["links"][0]["at"] = _ago(days=7, seconds=1)
    assert ul.verdict(s, cands, NOW) == rule.EXPIRED


def test_the_next_links_to_ask_follow_the_fixed_seed_and_skip_the_answered() -> None:
    cands = _ids(60)
    order = ul.in_order(sorted(cands))
    assert order == ul.in_order(sorted(cands, reverse=True)) and ul.SEED == 20261231
    s = _sample(cands, [ul.REMOVABLE] * 3 + [ul.UNVERIFIABLE])
    s["links"][-1]["tries"] = 1  # its retry is left
    assert ul.to_ask(s, cands) == [order[3], *order[4:40]]


def test_a_mixed_store_asks_every_candidate_in_turn() -> None:
    cands = _ids(60)
    s = _sample(cands, [ul.REMOVABLE] * 10, mixed=ISO)
    assert ul.to_ask(s, cands) == ul.in_order(sorted(cands))[10:]


def test_a_new_sample_draws_nothing_until_asked() -> None:
    s = ul.new_sample({"b", "a"})
    assert s == {"rule": "5.7", "candidates": ["a", "b"], "mixed": "", "links": []} and ul.is_new(s)
    assert not ul.is_new({"candidates": [], "links": []}) and not ul.is_new(None)


# --- what may drop ------------------------------------------------------------------------------------


def _entry(sample: dict[str, Any] | None, feed_done: str = ISO, started: str | None = None) -> dict[str, Any]:
    feed = {"next_page": 9, "started": started or ISO, "done": feed_done, "seen": {}}
    return {"previous_listed": 100, "sample": sample, "feed": feed}


def _unlisted(cands: set[str]) -> ul.Unlisted:
    return ul.Unlisted(candidates=set(cands))


def test_nothing_drops_as_a_block_before_the_feed_was_read_to_its_end() -> None:
    cands = _ids(60)
    s = _sample(cands, [ul.REMOVABLE] * 40)
    assert ul.may_drop(_entry(s, feed_done=""), _unlisted(cands), NOW) == (ul.FEED_NOT_READ, set())
    assert ul.may_drop({"sample": s}, _unlisted(cands), NOW) == (ul.FEED_NOT_READ, set())
    assert ul.may_drop(_entry(s, started=_ago(days=8)), _unlisted(cands), NOW) == (ul.FEED_NOT_READ, set())
    assert ul.may_drop(_entry(s, started=_ago(days=7)), _unlisted(cands), NOW) == (rule.PASSED, cands)


def test_no_sample_no_drop() -> None:
    assert ul.may_drop(_entry(None), _unlisted(_ids(5)), NOW) == (rule.NONE, set())


def test_a_kept_result_drops_nothing() -> None:
    cands = _ids(60)
    s = _sample(cands, [ul.KEEP] * 40)
    assert ul.may_drop(_entry(s), _unlisted(cands), NOW) == (ul.KEPT, set())


def test_a_mixed_store_drops_only_rows_whose_own_answer_is_removable() -> None:
    cands = _ids(60)
    s = _sample(cands, [ul.REMOVABLE] * 20 + [ul.KEEP] * 20 + [ul.UNVERIFIABLE], mixed=ISO)
    said, drops = ul.may_drop(_entry(s), _unlisted(cands), NOW)
    removable = {x["article_id"] for x in s["links"] if x["outcome"] == ul.REMOVABLE}
    assert said == ul.MIXED and drops == removable and len(drops) == 20


def test_an_answer_older_than_seven_days_does_not_drop_its_row() -> None:
    cands = _ids(60)
    s = _sample(cands, [ul.REMOVABLE] * 3, mixed=ISO)
    s["links"][0]["at"] = _ago(days=8)
    _, drops = ul.may_drop(_entry(s), _unlisted(cands), NOW)
    assert len(drops) == 2 and s["links"][0]["article_id"] not in drops


def test_a_sample_drawn_under_section_5_4_still_decides_by_its_own_rule() -> None:
    cands = _ids(45)
    links = [
        {"article_id": a, "handle": f"h{a}", "status": "404", "tries": 1, "at": ISO} for a in sorted(cands)[:40]
    ]
    old = {"candidates": sorted(cands), "links": links}
    assert ul.may_drop(_entry(old), _unlisted(cands), NOW) == (rule.PASSED, cands)
    links[0]["status"] = "200"
    links[1]["status"] = "200"
    links[2]["status"] = "200"
    links[3]["status"] = "200"
    links[4]["status"] = "200"
    assert ul.may_drop(_entry(old), _unlisted(cands), NOW) == (rule.FAILED, set())


# --- settling, carrying -------------------------------------------------------------------------------


def test_a_kept_result_marks_the_candidates_with_the_date_of_the_oldest_answer() -> None:
    cands = _ids(60)
    s = _sample(cands, [ul.KEEP] * 40)
    s["links"][3]["at"] = _ago(days=2)
    entry = {"sample": s}
    assert ul.settle(entry, cands, NOW) == ul.KEPT
    assert entry["sample"] is None and set(entry["kept"]) == cands
    assert set(entry["kept"].values()) == {_ago(days=2)}  # 30 days count from the oldest answer


def test_a_mixed_store_remembers_the_rows_that_were_kept() -> None:
    cands = _ids(60)
    s = _sample(cands, [ul.REMOVABLE] * 5 + [ul.KEEP] * 6)
    entry = {"sample": s}
    assert ul.settle(entry, cands, NOW) == ul.MIXED
    assert entry["sample"]["mixed"] == ISO
    assert set(entry["kept"]) == {x["article_id"] for x in s["links"] if x["outcome"] == ul.KEEP}


def test_carrying_a_sample_marks_rows_that_are_resolved_or_gone() -> None:
    cands = _ids(60)
    s = _sample(cands, [ul.REMOVABLE] * 3)
    a, b, c = (x["article_id"] for x in s["links"])
    now_unlisted = ul.Unlisted(renamed={a: "new-a"}, candidates=cands - {a, b, c} | {c})
    got = ul.carry(s, now_unlisted, NOW)
    by = {x["article_id"]: x["outcome"] for x in got["links"]}
    assert by == {a: ul.RESOLVED, b: ul.LEFT, c: ul.REMOVABLE}


def test_a_sample_that_expired_is_not_carried() -> None:
    cands = _ids(60)
    s = _sample(cands, [ul.REMOVABLE] * 3)
    s["links"][0]["at"] = _ago(days=8)
    assert ul.carry(s, _unlisted(cands), NOW) is None and ul.carry(None, _unlisted(cands), NOW) is None


def test_in_a_mixed_store_stale_answers_are_asked_again_and_new_candidates_join() -> None:
    cands = _ids(60)
    s = _sample(cands, [ul.REMOVABLE] * 3, mixed=ISO)
    old = s["links"][0]["article_id"]
    s["links"][0]["at"] = _ago(days=8)
    got = ul.carry(s, _unlisted(cands | {"new"}), NOW)
    assert "new" in got["candidates"] and got["mixed"] == ISO
    first = next(x for x in got["links"] if x["article_id"] == old)
    assert first["outcome"] == "" and ul.is_open(first)


# --- the file -----------------------------------------------------------------------------------------


def test_a_whole_sample_and_feed_note_are_valid_and_damaged_ones_are_not() -> None:
    cands = _ids(5)
    s = _sample(cands, [ul.REMOVABLE, ul.RENAME, ul.UNVERIFIABLE])
    s["links"][1]["new_handle"] = "new-a"
    assert ul.valid_sample(s)
    for damage in (
        lambda x: x["links"].append(dict(x["links"][0])),  # a link twice
        lambda x: x["links"][0].update(at="2027-01-02T06:00:00"),  # no timezone
        lambda x: x["links"][0].update(outcome="maybe"),
        lambda x: x["links"][0].update(new_handle="x"),  # only a rename has a new address
        lambda x: x["links"][0].update(tries=-1),
        lambda x: x["links"][0].update(handle=""),
        lambda x: x["links"][0].update(article_id="nope"),
        lambda x: x.update(mixed="yesterday"),
        lambda x: x.pop("rule"),
    ):
        bad = _sample(cands, [ul.REMOVABLE, ul.RENAME, ul.UNVERIFIABLE])
        bad["links"][1]["new_handle"] = "new-a"
        damage(bad)
        assert not _safe_valid(bad)
    entry = _entry(None)
    entry["kept"] = {"1": ISO}
    assert ul.valid_extras(entry)
    assert not ul.valid_extras({**entry, "kept": {"1": "2027-01-02T06:00:00"}})
    entry["feed"]["seen"] = {"1": ["h", "yes", ISO]}
    assert not ul.valid_extras(entry)


def _safe_valid(sample: dict[str, Any]) -> bool:
    try:
        return ul.valid_sample(sample)
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


# --- the product a page is about --------------------------------------------------------------------


def test_the_product_id_of_a_page() -> None:
    meta = 'var meta = {"product":{"id":8123456789,"gid":"gid://shopify/Product/8123456789"}};'
    assert dead.page_product_id(f"<script>{meta}</script>") == "8123456789"
    analytics = 'x={"pageType":"product","resourceType":"product","rtyp":"product","rid":8123456789}'
    assert dead.page_product_id(analytics) == "8123456789"
    assert dead.page_product_id(f"{meta} {analytics}") == "8123456789"  # both name the same one
    other = 'var meta = {"product":{"id":5,"gid":"x"}}; "rtyp":"product","rid":6'
    assert dead.page_product_id(other) == ""  # two different ones: not told
    assert dead.page_product_id("<html>nothing</html>") == ""
