"""expire_builds.py safety net (verifier MED-2): a build that ALREADY carries a customTime but is
referenced by a revision is on the lifecycle rule's delete path. It is reported in
``marked_but_referenced``, rescued by moving its customTime FORWARD (GCS never allows backward or
removal) and the run exits non-zero so the ``alert`` job raises an issue.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import _fake_gcs as fg  # noqa: E402
import expire_builds as eb  # noqa: E402
import refresh_store as rs  # noqa: E402
import test_expire_builds as teb  # noqa: E402

bid = teb.bid
NOW = datetime(2026, 11, 20, 3, 0, tzinfo=timezone.utc)
EARLIER = NOW - timedelta(hours=5)


def world(days: range = range(1, 6)) -> tuple[rs.GcsBuildStore, fg.FakeBucket]:
    client = fg.FakeClient()
    for d in days:
        client.b.put(bid(d), "dense.faiss")
        client.b.put(bid(d), rs.MANIFEST_NAME)
    return rs.GcsBuildStore("bkt", client=client), client.b


def mark_all(bucket: fg.FakeBucket, build: str, when: datetime = EARLIER) -> None:
    for name in bucket.objects:
        if name.startswith(f"builds/{build}/"):
            bucket.custom_times[name] = when


def times(bucket: fg.FakeBucket, build: str) -> set[datetime | None]:
    return {bucket.custom_times.get(n) for n in bucket.objects if n.startswith(f"builds/{build}/")}


def live_oldest() -> tuple[dict, dict]:  # type: ignore[type-arg]
    svc = teb.service([{"revisionName": "r-live", "percent": 100}])
    return svc, {"r-live": teb.env_rev(teb.pin_env(bid(1)))}


def test_fake_refuses_a_backward_or_removed_customtime() -> None:
    store, bucket = world()
    mark_all(bucket, bid(1))
    blob = next(iter(bucket.list_blobs(prefix=f"builds/{bid(1)}/")))
    blob.custom_time = EARLIER - timedelta(days=1)
    with pytest.raises(fg.BackwardCustomTime):
        blob.patch()
    blob.custom_time = None
    with pytest.raises(fg.BackwardCustomTime):
        blob.patch()
    assert times(bucket, bid(1)) == {EARLIER}


def test_local_store_never_moves_customtime_backward(tmp_path: Path) -> None:
    store = teb.make_store(tmp_path, range(1, 2))
    store.set_custom_time(bid(1), NOW)
    assert store.set_custom_time(bid(1), EARLIER) == 0  # skipped, like the GCS store (LOW-3)
    assert store.custom_time_of(bid(1)) == NOW


def test_extend_moves_forward_only_and_never_lowers_a_later_object() -> None:
    store, bucket = world(range(1, 2))
    names = sorted(bucket.objects)
    late = eb.FAR_FUTURE + timedelta(days=30)
    bucket.custom_times[names[0]] = late  # already beyond the target
    bucket.custom_times[names[1]] = EARLIER
    assert store.extend_custom_time(bid(1), eb.FAR_FUTURE) == 1  # only the one that was behind
    assert bucket.custom_times[names[0]] == late
    assert bucket.custom_times[names[1]] == eb.FAR_FUTURE
    assert all(t >= EARLIER for _, t in bucket.patch_log if t is not None)


def test_plan_reports_a_referenced_already_marked_build(tmp_path: Path) -> None:
    store, bucket = world()
    name = sorted(n for n in bucket.objects if n.startswith(f"builds/{bid(1)}/"))[0]
    bucket.custom_times[name] = EARLIER  # ONE object marked: partial marking still deletes it
    svc, revs = live_oldest()
    result = eb.plan(store, svc, revs, keep=3)
    assert result["marked_but_referenced"] == [bid(1)]
    assert bid(1) not in result["expire"] and bid(1) not in result["already_marked"]
    assert result["expire"] == [bid(2)]


def test_apply_rescues_the_live_oldest_build_forward_and_exits_non_zero(tmp_path: Path) -> None:
    store, bucket = world()
    mark_all(bucket, bid(1))
    svc, revs = live_oldest()
    args = teb.write_inputs(tmp_path, svc, revs)
    rc = eb.main([*args, "--apply"], store=store, fetcher=teb.FakeFetcher((svc, revs)))
    assert rc == eb.EXIT_MARKED_REFERENCED and rc != eb.EXIT_OK
    assert times(bucket, bid(1)) == {eb.FAR_FUTURE}  # the lifecycle rule can never match it
    assert all(t is not None and t >= EARLIER for _, t in bucket.patch_log)  # never backward
    assert times(bucket, bid(2)) != {None}  # the legitimate expiry still ran


def test_dry_run_reports_and_writes_nothing_but_still_exits_non_zero(tmp_path: Path) -> None:
    store, bucket = world()
    mark_all(bucket, bid(1))
    svc, revs = live_oldest()
    args = teb.write_inputs(tmp_path, svc, revs)
    assert eb.main(args, store=store) == eb.EXIT_MARKED_REFERENCED
    assert bucket.patch_log == [] and times(bucket, bid(1)) == {EARLIER}


def test_an_unreferenced_already_marked_build_is_left_alone(tmp_path: Path) -> None:
    store, bucket = world()
    mark_all(bucket, bid(2))  # waiting for the lifecycle rule, referenced by nobody
    svc, revs = live_oldest()
    args = teb.write_inputs(tmp_path, svc, revs)
    rc = eb.main([*args, "--apply"], store=store, fetcher=teb.FakeFetcher((svc, revs)))
    assert rc == eb.EXIT_OK
    assert times(bucket, bid(2)) == {EARLIER}  # not rescued, not re-marked
    assert not any(f"builds/{bid(2)}/" in n for n, _ in bucket.patch_log)


def test_a_reference_that_appears_only_in_the_fresh_check_is_rescued(tmp_path: Path) -> None:
    store, bucket = world()
    mark_all(bucket, bid(2))
    svc, revs = live_oldest()
    fresh_revs = {**revs, "r-new": teb.env_rev(teb.pin_env(bid(2)))}
    fresh_svc = teb.service(
        [{"revisionName": "r-live", "percent": 100}, {"revisionName": "r-new", "percent": 0}]
    )
    args = teb.write_inputs(tmp_path, svc, revs)
    rc = eb.main([*args, "--apply"], store=store, fetcher=teb.FakeFetcher((fresh_svc, fresh_revs)))
    assert rc == eb.EXIT_MARKED_REFERENCED
    assert times(bucket, bid(2)) == {eb.FAR_FUTURE}


def test_rescue_still_happens_when_the_fresh_fetch_fails(tmp_path: Path) -> None:
    store, bucket = world()
    mark_all(bucket, bid(1))
    svc, revs = live_oldest()
    args = teb.write_inputs(tmp_path, svc, revs)
    rc = eb.main([*args, "--apply"], store=store, fetcher=teb.FakeFetcher(eb.FetchError("boom")))
    assert rc != eb.EXIT_OK
    assert times(bucket, bid(1)) == {eb.FAR_FUTURE}  # the snapshot already proves the reference


def test_read_only_wrapper_refuses_extend(tmp_path: Path) -> None:
    store, _ = world()
    with pytest.raises(rs.StoreError):
        rs.ReadOnlyStore(store).extend_custom_time(bid(1), eb.FAR_FUTURE)


# --- LOW-3 / LOW-4 / second-run pin -------------------------------------------------------------


def test_set_custom_time_skips_objects_already_at_or_beyond_the_target_gcs() -> None:
    store, bucket = world(range(1, 2))
    names = sorted(bucket.objects)
    bucket.custom_times[names[0]] = eb.FAR_FUTURE  # an interrupted rescue left one object at 2100
    assert store.set_custom_time(bid(1), NOW) == len(names) - 1  # no 400, no decrease
    assert bucket.custom_times[names[0]] == eb.FAR_FUTURE
    assert all(bucket.custom_times[n] == NOW for n in names[1:])


def test_a_partially_rescued_build_that_became_unreferenced_is_marked_and_later_ones_proceed(
    tmp_path: Path,
) -> None:
    store, bucket = world(range(1, 7))
    first = sorted(n for n in bucket.objects if n.startswith(f"builds/{bid(1)}/"))[0]
    bucket.custom_times[first] = eb.FAR_FUTURE  # half-rescued, now referenced by nobody
    svc = teb.service([{"revisionName": "r-live", "percent": 100}])
    revs = {"r-live": teb.env_rev(teb.pin_env(bid(6)))}
    args = teb.write_inputs(tmp_path, svc, revs)
    rc = eb.main([*args, "--apply"], store=store, fetcher=teb.FakeFetcher((svc, revs)))
    assert rc == eb.EXIT_OK
    assert bucket.custom_times[first] == eb.FAR_FUTURE  # stays at 2100
    assert len(times(bucket, bid(1))) == 2 and None not in times(bucket, bid(1))
    assert None not in times(bucket, bid(2)) and None not in times(bucket, bid(3))  # not blocked


def test_failed_fresh_read_with_a_build_on_the_delete_path_exits_non_zero(tmp_path: Path) -> None:
    store, bucket = world(range(1, 4))  # three builds: nothing to expire, so no later fetch
    mark_all(bucket, bid(1))  # on the delete path, not referenced by the snapshot
    svc = teb.service([{"revisionName": "r-live", "percent": 100}])
    revs = {"r-live": teb.env_rev(teb.pin_env(bid(3)))}
    args = teb.write_inputs(tmp_path, svc, revs)
    rc = eb.main([*args, "--apply"], store=store, fetcher=teb.FakeFetcher(eb.FetchError("boom")))
    assert rc == eb.EXIT_MARKED_REFERENCED  # cannot rule out a reference: the alert must fire


def test_second_run_after_a_rescue_exits_zero_and_does_not_report_it_again(tmp_path: Path) -> None:
    store, bucket = world()
    mark_all(bucket, bid(1))
    svc, revs = live_oldest()
    args = teb.write_inputs(tmp_path, svc, revs)
    first = eb.main([*args, "--apply"], store=store, fetcher=teb.FakeFetcher((svc, revs)))
    assert first == eb.EXIT_MARKED_REFERENCED
    patches = len(bucket.patch_log)
    again = eb.main([*args, "--apply"], store=store, fetcher=teb.FakeFetcher((svc, revs)))
    assert again == eb.EXIT_OK
    assert eb.plan(store, svc, revs)["marked_but_referenced"] == []
    assert times(bucket, bid(1)) == {eb.FAR_FUTURE}
    assert not any(f"builds/{bid(1)}/" in n for n, _ in bucket.patch_log[patches:])


# --- a failing rescue, and a reference that appears between the rescue and the marking read -----


class ApiError(Exception):
    """Stands in for a google.api_core error (the script must not need the google libraries)."""


def test_a_rescue_that_fails_half_way_is_reported_and_the_other_builds_are_still_rescued(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store, bucket = world()
    mark_all(bucket, bid(1))
    mark_all(bucket, bid(2))
    real_patch = fg.FakeBlob.patch
    patched: list[str] = []

    def patch(blob: fg.FakeBlob) -> None:
        if blob.name.startswith(f"builds/{bid(1)}/"):
            if patched:  # the first object goes through, the second fails
                raise ApiError("503 backend error")
            patched.append(blob.name)
        real_patch(blob)

    monkeypatch.setattr(fg.FakeBlob, "patch", patch)
    svc, revs = live_oldest()
    revs = {**revs, "r-idle": teb.env_rev(teb.pin_env(bid(2)))}
    args = teb.write_inputs(tmp_path, svc, revs)
    rc = eb.main([*args, "--apply"], store=store, fetcher=teb.FakeFetcher((svc, revs)))
    out = capsys.readouterr()
    report = json.loads(out.out)
    assert rc == eb.EXIT_MARKED_REFERENCED
    assert report["rescue_failed"] == {bid(1): "ApiError: 503 backend error"}
    assert list(report["rescued"]) == [bid(2)]
    assert times(bucket, bid(2)) == {eb.FAR_FUTURE}
    assert "rescue FAILED" in out.err and bid(1) in out.err


def test_a_partly_marked_build_referenced_only_at_the_marking_read_is_alerted_and_rescued(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store, bucket = world()
    name = sorted(n for n in bucket.objects if n.startswith(f"builds/{bid(1)}/"))[0]
    bucket.custom_times[name] = EARLIER  # partly marked: still a marking candidate
    svc = teb.service([{"revisionName": "r-live", "percent": 100}])
    revs = {"r-live": teb.env_rev(teb.pin_env(bid(5)))}
    fresh = {**revs, "r-new": teb.env_rev(teb.pin_env(bid(1)))}
    args = teb.write_inputs(tmp_path, svc, revs)
    fetcher = teb.FakeFetcher((svc, revs), (svc, fresh))  # 1st: rescue read, then marking reads
    rc = eb.main([*args, "--apply"], store=store, fetcher=fetcher)
    report = json.loads(capsys.readouterr().out)
    assert rc == eb.EXIT_MARKED_REFERENCED
    assert report["skipped_referenced"] == [bid(1)]
    assert report["marked_but_referenced"] == [bid(1)]
    assert list(report["rescued"]) == [bid(1)]
    assert times(bucket, bid(1)) == {eb.FAR_FUTURE}


def test_a_skipped_referenced_build_without_any_customtime_is_not_alerted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store, bucket = world()
    svc = teb.service([{"revisionName": "r-live", "percent": 100}])
    revs = {"r-live": teb.env_rev(teb.pin_env(bid(5)))}
    fresh = {**revs, "r-new": teb.env_rev(teb.pin_env(bid(1)))}
    args = teb.write_inputs(tmp_path, svc, revs)
    rc = eb.main([*args, "--apply"], store=store, fetcher=teb.FakeFetcher((svc, fresh)))
    report = json.loads(capsys.readouterr().out)
    assert rc == eb.EXIT_OK
    assert report["skipped_referenced"] == [bid(1)]
    assert report["marked_but_referenced"] == [] and report["rescued"] == {}
    assert times(bucket, bid(1)) == {None}
