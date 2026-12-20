"""scripts/ops/expire_builds.py: selection, references, and a 10-day lifecycle simulation.

Hermetic: pure functions, a local directory store and an in-process model of the bucket lifecycle
rule ("delete objects under builds/ with daysSinceCustomTime >= 1", the live bucket rule). No cloud.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import expire_builds as eb  # noqa: E402
import refresh_store as rs  # noqa: E402


def bid(day: int) -> str:
    """Build id for day ``day`` of a fictional November (02:00 UTC)."""
    return f"202611{day:02d}T020000Z"


# --- select_builds_to_expire ---------------------------------------------------------------


def test_keeps_the_three_newest_and_expires_the_rest_ascending() -> None:
    builds = [bid(d) for d in (5, 1, 4, 2, 3, 6)]  # deliberately unsorted
    assert eb.select_builds_to_expire(builds, set()) == [bid(1), bid(2), bid(3)]


def test_fewer_than_keep_builds_expires_nothing() -> None:
    assert eb.select_builds_to_expire([bid(1), bid(2), bid(3)], set()) == []
    assert eb.select_builds_to_expire([], set()) == []


def test_a_referenced_build_is_never_expired_even_when_it_is_not_among_the_newest() -> None:
    builds = [bid(d) for d in range(1, 9)]
    assert eb.select_builds_to_expire(builds, {bid(2)}) == [bid(1), bid(3), bid(4), bid(5)]


def test_references_to_unknown_builds_are_ignored_and_invalid_ids_are_never_returned() -> None:
    builds = [bid(1), bid(2), bid(3), bid(4), "not-a-build", "../x", "20261105"]
    assert eb.select_builds_to_expire(builds, {"20300101T000000Z"}) == [bid(1)]


def test_keep_below_one_is_refused() -> None:
    with pytest.raises(ValueError):
        eb.select_builds_to_expire([bid(1)], set(), keep=0)


def test_duplicates_in_the_listing_do_not_shift_the_newest_window() -> None:
    assert eb.select_builds_to_expire([bid(1), bid(2), bid(3), bid(3), bid(4)], set()) == [bid(1)]


# --- referenced_build_ids ------------------------------------------------------------------


def rev(pin: str | None) -> dict[str, Any]:
    env = [{"name": "OTHER", "value": "x"}] + (
        [{"name": "INDEX_BUILD_ID", "value": pin}] if pin else []
    )
    return {"spec": {"containers": [{"env": env}]}}


def service(traffic: list[dict[str, Any]], template_pin: str | None = None) -> dict[str, Any]:
    # a real template always carries env vars (the old empty-env stub is now rejected as truncated)
    env = [{"name": "OTHER", "value": "x"}]
    env += [{"name": "INDEX_BUILD_ID", "value": template_pin}] if template_pin else []
    return {
        "status": {"traffic": traffic, "latestReadyRevisionName": "r-new"},
        "spec": {"template": {"spec": {"containers": [{"env": env}]}}},
    }


def test_traffic_tagged_template_and_other_revisions_are_all_referenced() -> None:
    svc = service(
        [
            {"revisionName": "r-serving", "percent": 100},
            {"revisionName": "r-tagged", "percent": 0, "tag": "ix-canary"},
            {"revisionName": "r-idle", "percent": 0},
        ],
        template_pin=bid(7),
    )
    revs = {
        "r-serving": rev(bid(6)),
        "r-tagged": rev(bid(2)),
        "r-idle": rev(bid(1)),  # no traffic, no tag: skipped as a traffic entry...
        "r-rollback": rev(bid(5)),  # ...but any supplied revision still protects its build
        "r-legacy": rev(None),
    }
    assert eb.referenced_build_ids(svc, revs) == {bid(6), bid(2), bid(1), bid(5), bid(7)}


def test_latest_revision_traffic_entry_resolves_through_latest_ready() -> None:
    svc = service([{"latestRevision": True, "percent": 100}])
    assert eb.referenced_build_ids(svc, {"r-new": rev(bid(3))}) == {bid(3)}


def test_missing_json_for_a_traffic_bearing_revision_fails_closed() -> None:
    svc = service([{"revisionName": "r-serving", "percent": 100}])
    with pytest.raises(eb.InputError):
        eb.referenced_build_ids(svc, {})
    tagged = service([{"revisionName": "r-t", "percent": 0, "tag": "t"}])
    with pytest.raises(eb.InputError):
        eb.referenced_build_ids(tagged, {})
    with pytest.raises(eb.InputError):
        eb.referenced_build_ids({"status": {}}, {})


def test_a_malformed_pin_value_references_nothing() -> None:
    assert eb.pin_of(rev("../etc")["spec"]) is None


def test_traffic_referenced_old_build_survives_the_plan(tmp_path: Path) -> None:
    root = tmp_path / "bucket"
    store = rs.LocalBuildStore(root)
    for d in range(1, 8):
        src = tmp_path / f"s{d}"
        src.mkdir()
        (src / "dense.faiss").write_bytes(b"x")
        (src / rs.MANIFEST_NAME).write_text("{}", encoding="utf-8")
        store.create_build(src, bid(d))
    half = root / "builds" / bid(9)  # half-published: no manifest, must not count as a newest build
    half.mkdir()
    (half / "dense.faiss").write_bytes(b"x")
    svc = service([{"revisionName": "r-old", "percent": 100}])
    result = eb.plan(store, svc, {"r-old": rev(bid(1))})
    assert result["expire"] == [bid(2), bid(3), bid(4)]
    assert result["keep_newest"] == [bid(5), bid(6), bid(7)] and bid(9) not in result["builds"]


# --- lifecycle simulation ------------------------------------------------------------------


class SimBucket:
    """Objects under builds/ with the lifecycle rule: delete iff customTime set and age >= 1 d."""

    def __init__(self) -> None:
        self.custom_time: dict[str, datetime | None] = {}

    def publish(self, build_id: str) -> None:
        assert build_id not in self.custom_time, "create-only"
        self.custom_time[build_id] = None

    def mark(self, build_ids: list[str], now: datetime) -> None:
        for b in build_ids:
            assert b in self.custom_time
            self.custom_time[b] = now

    def lifecycle(self, now: datetime) -> None:
        for b, ct in list(self.custom_time.items()):
            if ct is not None and now - ct >= timedelta(days=1):
                del self.custom_time[b]


class SimWorld:
    """Daily job: refresh -> rollout -> (only after a good rollout) retention -> lifecycle."""

    def __init__(self) -> None:
        self.bucket = SimBucket()
        self.serving: str | None = None
        self.previous: str | None = None
        self.start = datetime(2026, 11, 1, 2, tzinfo=timezone.utc)

    def day(self, d: int, *, refresh_ok: bool, rollout_ok: bool = True) -> None:
        now = self.start + timedelta(days=d - 1)
        if refresh_ok:
            self.bucket.publish(bid(d))
            if rollout_ok:
                self.previous, self.serving = self.serving, bid(d)
                referenced = {b for b in (self.serving, self.previous) if b}
                expire = eb.select_builds_to_expire(list(self.bucket.custom_time), referenced)
                marked = {b for b, ct in self.bucket.custom_time.items() if ct is not None}
                self.bucket.mark(eb.without_marked(expire, marked), now)
        self.bucket.lifecycle(now)

    def newest(self, n: int = 3) -> list[str]:
        return sorted(self.bucket.custom_time)[-n:]


def test_simulation_refresh_fails_ten_days_in_a_row_nothing_is_marked_or_lost() -> None:
    world = SimWorld()
    for d in (1, 2, 3):  # three builds: nothing is old enough to be marked yet
        world.day(d, refresh_ok=True)
    before = dict(world.bucket.custom_time)
    assert all(ct is None for ct in before.values())
    for d in range(4, 14):  # ten failing days: no new builds, retention never runs
        world.day(d, refresh_ok=False)
    assert world.bucket.custom_time == before  # no new build, no customTime set, nothing deleted
    assert world.serving in world.bucket.custom_time
    assert set(world.newest()) == {bid(1), bid(2), bid(3)}
    assert world.serving == bid(3) and world.previous == bid(2)


def test_simulation_failures_after_a_marking_only_lose_what_was_already_marked() -> None:
    world = SimWorld()
    for d in (1, 2, 3, 4):  # day 4 marks bid(1) (older than the 3 newest)
        world.day(d, refresh_ok=True)
    marked = {b for b, ct in world.bucket.custom_time.items() if ct is not None}
    assert marked == {bid(1)}
    for d in range(5, 15):
        world.day(d, refresh_ok=False)
    # no NEW marks during the failing days; the already-marked build aged out as designed
    assert set(world.bucket.custom_time) == {bid(2), bid(3), bid(4)}
    assert all(ct is None for ct in world.bucket.custom_time.values())
    assert world.serving == bid(4) and world.serving in world.bucket.custom_time


def test_simulation_daily_healthy_runs_actually_delete_old_builds_no_remark_loop() -> None:
    # Regression found by this simulation: re-marking an already-marked build every day pushed its
    # expiry back forever, so nothing was ever deleted.
    world = SimWorld()
    for d in range(1, 9):
        world.day(d, refresh_ok=True)
    # b1..b4 aged out (marked days 4..7, each deleted 1 day later); b5 (marked day 8) awaits deletion
    assert set(world.bucket.custom_time) == {bid(d) for d in range(5, 9)}
    assert world.serving == bid(8)


def test_simulation_only_ever_failing_still_keeps_the_pinned_serving_build() -> None:
    world = SimWorld()
    world.bucket.publish(bid(1))
    world.serving = bid(1)  # the one pinned build, nothing else ever published
    for d in range(2, 12):
        world.day(d, refresh_ok=False)
    assert list(world.bucket.custom_time) == [bid(1)]
    assert world.bucket.custom_time[bid(1)] is None


def test_simulation_healthy_week_then_ten_failing_days() -> None:
    world = SimWorld()
    for d in range(1, 8):
        world.day(d, refresh_ok=True)
    assert set(world.bucket.custom_time) == {bid(d) for d in (4, 5, 6, 7)}  # 4 (marked day 7) pending
    for d in range(8, 18):
        world.day(d, refresh_ok=False)
    # the pending ones age out; the serving build and the 3 newest remain
    assert set(world.bucket.custom_time) == {bid(5), bid(6), bid(7)} and world.serving == bid(7)


def test_simulation_builds_publish_but_rollout_keeps_failing_serving_build_survives() -> None:
    world = SimWorld()
    world.day(1, refresh_ok=True)  # serving = bid(1)
    for d in range(2, 12):  # ten days: published every day, every rollout fails -> no retention
        world.day(d, refresh_ok=True, rollout_ok=False)
    assert world.serving == bid(1) and bid(1) in world.bucket.custom_time
    assert all(ct is None for ct in world.bucket.custom_time.values())
    # even a retention run that DID happen would keep it: the serving build is referenced
    later = eb.select_builds_to_expire(list(world.bucket.custom_time), {bid(1)})
    assert bid(1) not in later and len(later) == 11 - 3 - 1


def test_simulation_a_marked_build_is_not_deleted_before_one_day() -> None:
    world = SimWorld()
    for d in range(1, 6):
        world.day(d, refresh_ok=True)
    # day 4 marked bid(1), day 5 marked bid(2); the rule deletes 1 day after the mark
    assert bid(1) not in world.bucket.custom_time  # marked day 4, gone on day 5
    assert world.bucket.custom_time[bid(2)] is not None  # marked just now: age 0, still there
    world.day(6, refresh_ok=True)
    assert bid(2) not in world.bucket.custom_time  # 1 day old: gone


# --- CLI -----------------------------------------------------------------------------------


def test_cli_refuses_keep_zero_and_unreadable_inputs(tmp_path: Path) -> None:
    svc = tmp_path / "service.json"
    svc.write_text(json.dumps(service([])), encoding="utf-8")
    revs = tmp_path / "revs"
    revs.mkdir()
    base = ["--bucket", "b", "--service-json", str(svc), "--revisions-dir", str(revs)]
    assert eb.main([*base, "--keep", "0"]) == eb.EXIT_USAGE
    svc.write_text("{nope", encoding="utf-8")
    assert eb.main(base) == eb.EXIT_INPUT
    (revs / "r.json").write_text("[]", encoding="utf-8")
    svc.write_text(json.dumps(service([])), encoding="utf-8")
    assert eb.main(base) == eb.EXIT_INPUT  # a revision file that is not an object


# --- retention protection: ANY revision, every container, every mechanism, re-checked ----------
# Architect decision 2026-12-20: never mark a build referenced by any existing revision (serving
# or not, tagged or not), plus the 3 newest; re-check immediately before each customTime write.


def env_rev(*containers: list[dict[str, Any]], init: list[dict[str, Any]] | None = None) -> dict:
    """A revision with one container per env list (and optional init-container env)."""
    spec: dict[str, Any] = {"containers": [{"env": env} for env in containers]}
    if init is not None:
        spec["initContainers"] = [{"env": init}]
    return {"spec": spec}


def pin_env(build: str) -> list[dict[str, Any]]:
    return [{"name": "INDEX_BUILD_ID", "value": build}]


def make_store(tmp_path: Path, days: range) -> rs.LocalBuildStore:
    store = rs.LocalBuildStore(tmp_path / "bucket")
    for d in days:
        src = tmp_path / f"src{d}"
        src.mkdir()
        (src / "dense.faiss").write_bytes(b"x")
        (src / rs.MANIFEST_NAME).write_text("{}", encoding="utf-8")
        store.create_build(src, bid(d))
    return store


def write_inputs(
    tmp_path: Path, svc: dict[str, Any], revs: dict[str, dict[str, Any]]
) -> list[str]:
    svc_path = tmp_path / "service.json"
    svc_path.write_text(json.dumps(svc), encoding="utf-8")
    rev_dir = tmp_path / "revs"
    rev_dir.mkdir(exist_ok=True)
    for name, body in revs.items():
        (rev_dir / f"{name}.json").write_text(json.dumps(body), encoding="utf-8")
    return ["--bucket", "b", "--service-json", str(svc_path), "--revisions-dir", str(rev_dir)]


class FakeFetcher:
    """Injectable Cloud Run reader: returns each queued state in turn (the last one repeats)."""

    def __init__(self, *states: Any) -> None:
        self.states = list(states)
        self.calls = 0

    def fetch(self) -> Any:
        self.calls += 1
        state = self.states[min(self.calls - 1, len(self.states) - 1)]
        if isinstance(state, Exception):
            raise state
        return state


def live_oldest_world() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    svc = service([{"revisionName": "r-live", "percent": 100}])
    return svc, {"r-live": env_rev(pin_env(bid(1)))}


def test_live_build_oldest_of_five_is_never_marked_in_the_plan(tmp_path: Path) -> None:
    store = make_store(tmp_path, range(1, 6))
    svc, revs = live_oldest_world()
    result = eb.plan(store, svc, revs, keep=3)
    assert bid(1) not in result["expire"]
    assert result["expire"] == [bid(2)] and result["keep_newest"] == [bid(3), bid(4), bid(5)]


def test_live_build_oldest_of_five_is_never_marked_with_apply(tmp_path: Path) -> None:
    store = make_store(tmp_path, range(1, 6))
    svc, revs = live_oldest_world()
    args = write_inputs(tmp_path, svc, revs)
    fetcher = FakeFetcher((svc, revs))
    assert eb.main([*args, "--apply"], store=store, fetcher=fetcher) == eb.EXIT_OK
    assert store.custom_time_of(bid(1)) is None  # the live (oldest) build is untouched
    assert store.custom_time_of(bid(2)) is not None  # the only legitimately expirable one
    assert all(store.custom_time_of(bid(d)) is None for d in (3, 4, 5))


def test_tagged_no_traffic_and_zero_percent_untagged_old_revisions_each_protect(
    tmp_path: Path,
) -> None:
    store = make_store(tmp_path, range(1, 8))
    svc = service(
        [
            {"revisionName": "r-live", "percent": 100},
            {"revisionName": "r-tagged", "percent": 0, "tag": "ix-canary"},
            {"revisionName": "r-zero", "percent": 0},
        ]
    )
    revs = {
        "r-live": env_rev(pin_env(bid(7))),
        "r-tagged": env_rev(pin_env(bid(1))),
        "r-zero": env_rev(pin_env(bid(2))),
        "r-unlisted-old": env_rev(pin_env(bid(3))),  # not in status.traffic at all
    }
    result = eb.plan(store, svc, revs, keep=3)
    assert result["referenced"] == [bid(1), bid(2), bid(3), bid(7)]
    assert result["expire"] == [bid(4)]  # 5,6,7 are the 3 newest; 1,2,3 are referenced


def test_a_build_referenced_only_by_a_non_first_container_is_protected() -> None:
    svc = service([{"revisionName": "r", "percent": 100}])
    revs = {"r": env_rev([{"name": "OTHER", "value": "x"}], pin_env(bid(2)))}
    assert eb.referenced_build_ids(svc, revs) == {bid(2)}
    sidecar_template = {
        "status": {"traffic": [{"revisionName": "r", "percent": 100}]},
        "spec": {
            "template": {
                "spec": {"containers": [{"env": [{"name": "OTHER", "value": "x"}]}, {"env": pin_env(bid(4))}]}
            }
        },
    }
    assert eb.referenced_build_ids(sidecar_template, revs) == {bid(2), bid(4)}
    init_only = {"r": env_rev([{"name": "OTHER", "value": "x"}], init=pin_env(bid(3)))}
    assert eb.referenced_build_ids(svc, init_only) == {bid(3)}


@pytest.mark.parametrize(
    "value",
    [
        f"gs://asa-demo-indices-stylemaitri-prod/builds/{bid(2)}/",
        f"gs://bucket/prefix/builds/{bid(2)}",
        f"file:///data/builds/{bid(2)}/dense.faiss",
    ],
)
def test_a_build_named_through_another_env_value_is_protected(value: str) -> None:
    svc = service([{"revisionName": "r", "percent": 100}])
    revs = {"r": env_rev([{"name": "INDEX_STORE_URI", "value": value}])}
    assert eb.referenced_build_ids(svc, revs) == {bid(2)}
    elsewhere = {"r": env_rev([{"name": "SOME_OTHER_VAR", "value": value}])}
    assert eb.referenced_build_ids(svc, elsewhere) == {bid(2)}  # any env value, conservatively


@pytest.mark.parametrize("name", ["INDEX_BUILD_ID", "INDEX_STORE_URI"])
def test_value_from_on_a_variable_that_can_name_a_build_fails_closed(name: str) -> None:
    ref = {"name": name, "valueFrom": {"secretKeyRef": {"name": "s", "key": "k"}}}
    svc = service([{"revisionName": "r", "percent": 100}])
    with pytest.raises(eb.InputError):
        eb.referenced_build_ids(svc, {"r": env_rev([ref])})
    template = {
        "status": {"traffic": [{"revisionName": "r", "percent": 100}]},
        "spec": {"template": {"spec": {"containers": [{"env": [ref]}]}}},
    }
    with pytest.raises(eb.InputError):
        eb.referenced_build_ids(template, {"r": env_rev(pin_env(bid(1)))})


def test_value_from_on_an_unrelated_variable_is_fine() -> None:
    ref = {"name": "GROQ_API_KEY", "valueFrom": {"secretKeyRef": {"name": "s", "key": "k"}}}
    svc = service([{"revisionName": "r", "percent": 100}])
    assert eb.referenced_build_ids(svc, {"r": env_rev([ref], pin_env(bid(1)))}) == {bid(1)}


def test_empty_revision_list_and_malformed_json_fail_closed() -> None:
    svc = service([])
    with pytest.raises(eb.InputError):
        eb.referenced_build_ids(svc, {})  # nothing listed must never read as "nothing referenced"
    for bad in ({"r": []}, {"r": {"spec": []}}, {"r": {"spec": {"containers": "x"}}},
                {"r": {"spec": {"containers": [{"env": {"a": 1}}]}}}):
        with pytest.raises(eb.InputError):
            eb.referenced_build_ids(svc, bad)  # type: ignore[arg-type]


def test_recheck_a_build_referenced_by_the_fresh_fetch_is_not_marked(tmp_path: Path) -> None:
    store = make_store(tmp_path, range(1, 7))
    svc = service([{"revisionName": "r-live", "percent": 100}])
    snapshot = {"r-live": env_rev(pin_env(bid(6)))}
    # between the snapshot and the marking a deploy created a revision pinned to build 1
    fresh_revs = {**snapshot, "r-new": env_rev(pin_env(bid(1)))}
    fresh_svc = service(
        [{"revisionName": "r-live", "percent": 100}, {"revisionName": "r-new", "percent": 0, "tag": "t"}]
    )
    args = write_inputs(tmp_path, svc, snapshot)
    fetcher = FakeFetcher((fresh_svc, fresh_revs))
    assert eb.plan(store, svc, snapshot)["expire"] == [bid(1), bid(2), bid(3)]
    assert eb.main([*args, "--apply"], store=store, fetcher=fetcher) == eb.EXIT_OK
    assert store.custom_time_of(bid(1)) is None  # protected by the fresh data only
    assert store.custom_time_of(bid(2)) is not None and store.custom_time_of(bid(3)) is not None
    assert fetcher.calls == 3  # one fresh fetch per candidate build, immediately before its write


def test_recheck_runs_per_build_so_a_reference_appearing_mid_loop_is_honoured(
    tmp_path: Path,
) -> None:
    store = make_store(tmp_path, range(1, 7))
    svc, live = service([{"revisionName": "r-live", "percent": 100}]), {"r-live": env_rev(pin_env(bid(6)))}
    later = {**live, "r-x": env_rev(pin_env(bid(3)))}
    later_svc = service(
        [{"revisionName": "r-live", "percent": 100}, {"revisionName": "r-x", "percent": 0}]
    )
    args = write_inputs(tmp_path, svc, live)
    fetcher = FakeFetcher((svc, live), (svc, live), (later_svc, later))
    assert eb.main([*args, "--apply"], store=store, fetcher=fetcher) == eb.EXIT_OK
    assert store.custom_time_of(bid(1)) is not None and store.custom_time_of(bid(2)) is not None
    assert store.custom_time_of(bid(3)) is None


@pytest.mark.parametrize(
    "state",
    [
        "fetch-error",
        ({"status": {"traffic": []}}, {}),  # fresh fetch returned an empty revision list
        ({"status": {}}, {"r": env_rev(pin_env(bid(6)))}),  # no status.traffic
    ],
)
def test_a_failed_or_empty_fresh_fetch_marks_nothing_and_exits_non_zero(
    tmp_path: Path, state: Any
) -> None:
    if state == "fetch-error":
        state = eb.FetchError("boom")
    store = make_store(tmp_path, range(1, 7))
    svc, live = service([{"revisionName": "r-live", "percent": 100}]), {"r-live": env_rev(pin_env(bid(6)))}
    args = write_inputs(tmp_path, svc, live)
    rc = eb.main([*args, "--apply"], store=store, fetcher=FakeFetcher(state))
    assert rc != eb.EXIT_OK
    assert all(store.custom_time_of(bid(d)) is None for d in range(1, 7))


def test_apply_without_a_way_to_re_check_is_refused_and_marks_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RUN_ACCESS_TOKEN", raising=False)
    store = make_store(tmp_path, range(1, 7))
    svc, live = service([{"revisionName": "r-live", "percent": 100}]), {"r-live": env_rev(pin_env(bid(6)))}
    args = write_inputs(tmp_path, svc, live)
    assert eb.main([*args, "--apply"], store=store) != eb.EXIT_OK
    assert all(store.custom_time_of(bid(d)) is None for d in range(1, 7))


STUB_SPECS = [
    pytest.param({}, id="no-spec"),
    pytest.param({"spec": {}}, id="empty-spec"),
    pytest.param({"spec": {"containers": []}}, id="no-containers"),
    pytest.param({"spec": {"containers": [{}]}}, id="container-without-env"),
    pytest.param({"spec": {"containers": [{"env": []}]}}, id="first-container-empty-env"),
    pytest.param({"spec": {"containers": [{"env": None}]}}, id="env-null"),
    pytest.param({"spec": {"containers": [{"env": "x"}]}}, id="env-not-a-list"),
    pytest.param(
        {"spec": {"containers": [{"env": [{"name": "A", "value": "1"}]}, {}]}},
        id="second-container-without-env",
    ),
]


@pytest.mark.parametrize("stub", STUB_SPECS)
def test_a_stub_revision_in_the_snapshot_fails_closed(stub: dict[str, Any]) -> None:
    # a truncated list item (e.g. the rollback or a tagged no-traffic revision) must not read as
    # "references nothing"
    svc = service([{"revisionName": "r-live", "percent": 100}])
    revs = {"r-live": env_rev(pin_env(bid(1))), "r-stub": {"metadata": {"name": "r-stub"}, **stub}}
    with pytest.raises(eb.InputError):
        eb.referenced_build_ids(svc, revs)


@pytest.mark.parametrize("stub", STUB_SPECS)
def test_a_stubbed_service_template_fails_closed(stub: dict[str, Any]) -> None:
    template = {"template": {"spec": stub.get("spec")}} if "spec" in stub else {}
    svc = {
        "status": {"traffic": [{"revisionName": "r-live", "percent": 100}]},
        "spec": template,
    }
    with pytest.raises(eb.InputError):
        eb.referenced_build_ids(svc, {"r-live": env_rev(pin_env(bid(1)))})


@pytest.mark.parametrize("stub", STUB_SPECS)
def test_a_stub_revision_in_the_fresh_fetch_marks_nothing(tmp_path: Path, stub: dict[str, Any]) -> None:
    store = make_store(tmp_path, range(1, 7))
    svc = service([{"revisionName": "r-live", "percent": 100}])
    live = {"r-live": env_rev(pin_env(bid(6)))}
    args = write_inputs(tmp_path, svc, live)
    fresh = (svc, {**live, "r-stub": {"metadata": {"name": "r-stub"}, **stub}})
    rc = eb.main([*args, "--apply"], store=store, fetcher=FakeFetcher(fresh))
    assert rc != eb.EXIT_OK
    assert all(store.custom_time_of(bid(d)) is None for d in range(1, 7))


def test_a_stub_revision_in_the_snapshot_files_exits_non_zero(tmp_path: Path) -> None:
    store = make_store(tmp_path, range(1, 7))
    svc = service([{"revisionName": "r-live", "percent": 100}])
    revs = {"r-live": env_rev(pin_env(bid(6))), "r-stub": {"spec": {"containers": [{}]}}}
    args = write_inputs(tmp_path, svc, revs)
    fetcher = FakeFetcher((svc, {"r-live": revs["r-live"]}))
    assert eb.main([*args, "--apply"], store=store, fetcher=fetcher) == eb.EXIT_INPUT
    assert fetcher.calls == 0 and all(store.custom_time_of(bid(d)) is None for d in range(1, 7))


def test_a_non_first_container_may_have_an_empty_env_list() -> None:
    svc = service([{"revisionName": "r", "percent": 100}])
    revs = {"r": env_rev([{"name": "A", "value": "1"}], [], [])}
    assert eb.referenced_build_ids(svc, revs) == set()


def test_known_limit_a_list_that_silently_omits_an_untagged_zero_percent_revision(
    tmp_path: Path,
) -> None:
    """KNOWN LIMIT, asserted as current behaviour (not a desired one).

    A revision list that is a well-formed 200 response but silently omits an UNTAGGED revision at
    0 % traffic (no ``continue`` token, not named in ``status.traffic``) is indistinguishable from a
    list that never had it, so the build only that revision pins is NOT protected. Nothing in the
    response says the list is short. Backstops, in order: (1) the traffic/tag check fails closed
    when a revision named in ``status.traffic`` is missing from the list; (2) the service TEMPLATE
    is scanned too, so the pin the next deploy would inherit is protected; (3) the 1-day
    ``customTime`` delay leaves a day before the lifecycle rule deletes, and a rollout re-pins.
    """
    store = make_store(tmp_path, range(1, 7))
    svc = service([{"revisionName": "r-live", "percent": 100}])
    complete = {"r-live": env_rev(pin_env(bid(6))), "r-hidden": env_rev(pin_env(bid(1)))}
    omitted = {"r-live": complete["r-live"]}  # a 200 list that lost the untagged 0 % revision
    assert bid(1) not in eb.plan(store, svc, complete)["expire"]  # protected when listed
    assert bid(1) in eb.plan(store, svc, omitted)["expire"]  # undetected when silently omitted
    args = write_inputs(tmp_path, svc, omitted)
    assert eb.main([*args, "--apply"], store=store, fetcher=FakeFetcher((svc, omitted))) == eb.EXIT_OK
    assert store.custom_time_of(bid(1)) is not None


def knative_page(names: list[str], cont: str | None = None) -> dict[str, Any]:
    meta = {"continue": cont} if cont else {}
    return {"metadata": meta, "items": [{"metadata": {"name": n}, **env_rev(pin_env(bid(1)))} for n in names]}


def test_fetcher_follows_pagination_and_sends_the_token_only_as_a_header() -> None:
    requests: list[tuple[str, dict[str, str]]] = []
    pages = {
        "svc": {"metadata": {"name": "asa"}, "status": {"traffic": []}},
        None: knative_page(["r1", "r2"], cont="tok2"),
        "tok2": knative_page(["r3"]),
    }

    def http_get(url: str, headers: dict[str, str]) -> dict[str, Any]:
        requests.append((url, headers))
        if "/revisions" not in url:
            return pages["svc"]
        return pages["tok2"] if "continue=tok2" in url else pages[None]

    fetcher = eb.KnativeRunFetcher("proj", "asia-south1", "asa", "SECRET-TOKEN", http_get=http_get)
    svc, revs = fetcher.fetch()
    assert sorted(revs) == ["r1", "r2", "r3"] and svc["metadata"]["name"] == "asa"
    urls = [u for u, _ in requests]
    assert urls[0] == (
        "https://asia-south1-run.googleapis.com/apis/serving.knative.dev/v1/"
        "namespaces/proj/services/asa"
    )
    assert all("SECRET-TOKEN" not in u for u in urls)
    assert all(h["Authorization"] == "Bearer SECRET-TOKEN" for _, h in requests)
    assert any("labelSelector=serving.knative.dev%2Fservice%3Dasa" in u for u in urls)
    assert len([u for u in urls if "/revisions" in u]) == 2


def test_fetcher_errors_never_leak_the_token(monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.error

    def boom(*_a: Any, **_k: Any) -> Any:
        raise urllib.error.HTTPError("https://x/?t=SECRET-TOKEN", 403, "SECRET-TOKEN denied", {}, None)  # type: ignore[arg-type]

    monkeypatch.setattr(eb.urllib.request, "urlopen", boom)
    fetcher = eb.KnativeRunFetcher("p", "r", "s", "SECRET-TOKEN")
    with pytest.raises(eb.FetchError) as err:
        fetcher.fetch()
    assert "SECRET-TOKEN" not in str(err.value) and "403" in str(err.value)


def test_fetcher_rejects_a_non_object_response() -> None:
    def http_get(url: str, headers: dict[str, str]) -> Any:
        return ["not", "an", "object"]

    with pytest.raises(eb.FetchError):
        eb.KnativeRunFetcher("p", "r", "s", "t", http_get=http_get).fetch()
