"""scripts/ops/refresh_index.py: stages, gates, dry run, create-only publish, exit codes.

Hermetic: tiny synthetic builds (real FAISS + BM25, hashing embedder) in ``tmp_path``, a local
directory store standing in for the bucket, the fetch summary built in memory. No network, no cloud.
The fetch and build stages live in the incremental builder (docs/ops/catalogue-refresh-integration.md);
here the orchestrator receives their outputs: a build directory and a ``fetch.json``.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import refresh_index as ri  # noqa: E402
import refresh_store as rs  # noqa: E402

from src.config.store_registry import STORE_REGISTRY, refreshable_stores  # noqa: E402
from src.retrieval.build_manifest import load_manifest  # noqa: E402
from tests._index_fixtures import make_rows, write_build, write_index_files  # noqa: E402

PREV_ID = "20261115T020000Z"
NOW = datetime(2026, 11, 16, 2, 0, tzinfo=timezone.utc)
NEW_ID = "20261116T020000Z"
REFRESHABLE = sorted(refreshable_stores())
N = 25


def _prev_counts() -> dict[str, int]:
    return {**dict.fromkeys(REFRESHABLE, N), "myntra": 10}  # myntra: indexed, never refreshed


@pytest.fixture()
def bucket(tmp_path: Path) -> Path:
    root = tmp_path / "bucket"
    write_build(root, PREV_ID, _prev_counts(), publish_pointer=False)
    return root


def _summary(failing: dict[str, str] | None = None) -> dict[str, Any]:
    """A delta_fetch-shaped fetch.json: ``ok`` for every refreshable store unless named in ``failing``."""
    return {
        "mode": "delta_fetch",
        "stores": [
            {"slug": slug, "status": (failing or {}).get(slug, "ok"), "mode": "feed", "items": 3}
            for slug in REFRESHABLE
        ],
    }


def _built(tmp_path: Path, counts: dict[str, int] | None = None) -> Path:
    """The build directory the builder hands over: index files, no manifest yet."""
    out = tmp_path / "built"
    write_index_files(make_rows(counts or _prev_counts()), out)
    return out


def _run(
    tmp_path: Path,
    bucket: Path,
    *,
    publish: bool = False,
    summary: dict[str, Any] | None = None,
    counts: dict[str, int] | None = None,
    built: Path | None = None,
    now: datetime = NOW,
):
    store: rs.BuildStore = rs.LocalBuildStore(bucket)
    if not publish:
        store = rs.ReadOnlyStore(store)
    return ri.run_refresh(
        work=tmp_path / "work",
        store=store,
        built_dir=built or _built(tmp_path, counts),
        fetch_summary=summary or _summary(),
        publish=publish,
        git_sha="deadbeef",
        now=lambda: now,
    )


def _ids(bucket: Path) -> list[str]:
    return rs.LocalBuildStore(bucket).list_build_ids()


def test_dry_run_does_everything_except_publish(tmp_path: Path, bucket: Path) -> None:
    s = _run(tmp_path, bucket)
    assert (s.ok, s.exit_code, s.dry_run, s.published) == (True, 0, True, False)
    assert s.build_id == NEW_ID and s.previous_build_id == PREV_ID
    assert s.fresh_stores == s.refreshable_stores == len(REFRESHABLE) == 38
    assert s.total_items == 38 * N + 10 and s.count_delta_pct == 0.0
    assert _ids(bucket) == [PREV_ID]  # nothing uploaded
    assert (tmp_path / "built" / "build_manifest.json").is_file()  # manifest written locally


def test_publish_creates_the_new_build_and_never_touches_the_previous_one(
    tmp_path: Path, bucket: Path
) -> None:
    before = rs.LocalBuildStore(bucket).list_objects(PREV_ID)
    s = _run(tmp_path, bucket, publish=True)
    assert s.ok and s.published and s.exit_code == 0
    assert _ids(bucket) == [PREV_ID, NEW_ID]
    assert rs.LocalBuildStore(bucket).list_objects(PREV_ID) == before
    manifest = load_manifest(bucket / "builds" / NEW_ID)
    assert manifest.previous_build_id == PREV_ID and manifest.git_sha == "deadbeef"
    stamped = {e.slug: e.source_updated_at for e in manifest.stores}
    assert stamped["libas"] == NOW.isoformat()
    assert stamped["myntra"] is None  # not refreshed, no previous timestamp


def test_stores_that_failed_to_fetch_keep_their_old_timestamp_and_the_summary_names_them(
    tmp_path: Path, bucket: Path
) -> None:
    failing = {slug: "challenge" for slug in REFRESHABLE[:10]}
    s = _run(tmp_path, bucket, publish=True, summary=_summary(failing))
    assert s.ok and s.fresh_stores == 28
    assert {r["slug"] for r in s.stores if r["status"] == "challenge"} == set(REFRESHABLE[:10])
    assert s.store_counts[REFRESHABLE[0]] == {"previous": N, "new": N}  # carried, not lost
    stamped = {
        e.slug: e.source_updated_at for e in load_manifest(bucket / "builds" / NEW_ID).stores
    }
    assert stamped[REFRESHABLE[0]] is None and stamped[REFRESHABLE[-1]] == NOW.isoformat()


def test_partial_stores_count_as_fresh(tmp_path: Path, bucket: Path) -> None:
    summary = _summary({slug: "partial" for slug in REFRESHABLE[:20]})
    s = _run(tmp_path, bucket, summary=summary)
    assert s.ok and s.fresh_stores == 38


def test_too_few_fresh_stores_fails_with_exit_3_and_changes_nothing(
    tmp_path: Path, bucket: Path
) -> None:
    failing = {slug: "rate_limited" for slug in REFRESHABLE[:20]}  # 18/38 fresh < 50%
    s = _run(tmp_path, bucket, publish=True, summary=_summary(failing))
    assert (s.ok, s.exit_code, s.published) == (False, ri.EXIT_FETCH, False)
    assert s.failure and s.failure["code"] == "too_few_fresh_stores"
    assert _ids(bucket) == [PREV_ID]


def test_a_fetch_summary_without_stores_fails_closed(tmp_path: Path, bucket: Path) -> None:
    s = _run(tmp_path, bucket, publish=True, summary={"mode": "delta_fetch"})
    assert s.exit_code == ri.EXIT_FETCH and s.failure["code"] == "bad_fetch_summary"  # type: ignore[index]
    assert _ids(bucket) == [PREV_ID]


def test_per_store_count_drop_fails_validation_and_nothing_is_published(
    tmp_path: Path, bucket: Path
) -> None:
    s = _run(tmp_path, bucket, publish=True, counts={**_prev_counts(), "libas": 5})
    assert (s.exit_code, s.published) == (ri.EXIT_VALIDATE, False)
    assert (
        s.failure
        and s.failure["code"] == "store_count_drop"
        and "libas: 25 -> 5" in s.failure["message"]
    )
    assert _ids(bucket) == [PREV_ID]


def test_total_count_gate_of_the_existing_verifier_applies(tmp_path: Path, bucket: Path) -> None:
    s = _run(tmp_path, bucket, publish=True, counts=dict.fromkeys(REFRESHABLE, 10))
    assert s.exit_code == ri.EXIT_VALIDATE and s.failure["code"] == "manifest_refused"  # type: ignore[index]
    assert "count_gate" in s.failure["message"]  # type: ignore[index]
    assert _ids(bucket) == [PREV_ID]


def test_missing_build_dir_refuses_to_publish(tmp_path: Path, bucket: Path) -> None:
    s = _run(tmp_path, bucket, publish=True, built=tmp_path / "nowhere")
    assert s.exit_code == ri.EXIT_BUILD and s.failure["code"] == "no_build_dir"  # type: ignore[index]
    assert _ids(bucket) == [PREV_ID]


def test_incomplete_build_dir_is_refused_by_the_manifest_step(tmp_path: Path, bucket: Path) -> None:
    built = _built(tmp_path)
    (built / "bm25.pkl").unlink()
    s = _run(tmp_path, bucket, publish=True, built=built)
    assert s.exit_code == ri.EXIT_VALIDATE and s.failure["code"] == "manifest_refused"  # type: ignore[index]
    assert _ids(bucket) == [PREV_ID]


def test_a_build_id_not_newer_than_the_previous_one_is_refused(
    tmp_path: Path, bucket: Path
) -> None:
    s = _run(tmp_path, bucket, now=datetime(2026, 11, 15, 2, 0, tzinfo=timezone.utc))
    assert s.exit_code == ri.EXIT_BUILD and s.failure["code"] == "build_id_not_newer"  # type: ignore[index]


def test_publish_onto_an_existing_prefix_is_refused_and_overwrites_nothing(
    tmp_path: Path, bucket: Path
) -> None:
    # A half-published build (no manifest) already sits at the id this run would use.
    stray = bucket / "builds" / NEW_ID
    stray.mkdir(parents=True)
    (stray / "dense.faiss").write_bytes(b"theirs")
    s = _run(tmp_path, bucket, publish=True)
    assert (s.exit_code, s.published) == (ri.EXIT_PUBLISH, False)
    assert s.failure["code"] == "publish_failed"  # type: ignore[index]
    assert (stray / "dense.faiss").read_bytes() == b"theirs"


def test_unreadable_previous_manifest_fails_closed(tmp_path: Path, bucket: Path) -> None:
    (bucket / "builds" / PREV_ID / "build_manifest.json").write_text("{not json", encoding="utf-8")
    s = _run(tmp_path, bucket)
    assert s.exit_code == ri.EXIT_VALIDATE and s.failure["code"] == "previous_unreadable"  # type: ignore[index]


def test_first_publish_with_no_previous_build_skips_count_gates(tmp_path: Path) -> None:
    s = _run(tmp_path, tmp_path / "empty-bucket", publish=True)
    assert s.ok and s.previous_build_id is None and s.count_delta_pct is None
    assert any("first publish" in n for n in s.notes)


def test_opted_out_store_does_not_count_towards_the_fetch_gate(
    tmp_path: Path, bucket: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opted = frozenset(REFRESHABLE) - {"libas"}
    monkeypatch.setattr(ri, "refreshable_stores", lambda: opted)
    s = _run(tmp_path, bucket)
    assert s.refreshable_stores == 37 and s.fresh_stores == 37 and s.ok
    assert all(r["slug"] != "libas" for r in s.stores)
    assert s.store_counts["libas"] == {"previous": N, "new": N}  # carried over, still served


def test_validate_store_counts_boundaries() -> None:
    from src.retrieval.build_manifest import StoreEntry

    def load_like(counts: dict[str, int]):
        class _M:
            stores = [StoreEntry(slug=k, items=v) for k, v in counts.items()]

        return _M()

    prev = load_like({"libas": 100, "tiny": 10, "gone": 5})
    ri.validate_store_counts(
        load_like({"libas": 50, "tiny": 1, "gone": 1}), prev
    )  # exactly -50%: ok
    with pytest.raises(ri.RefreshError):
        ri.validate_store_counts(load_like({"libas": 49, "tiny": 10, "gone": 1}), prev)
    with pytest.raises(ri.RefreshError):
        ri.validate_store_counts(load_like({"libas": 100, "tiny": 10}), prev)  # 'gone' vanished


def _cli(tmp_path: Path, bucket: Path, *extra: str, environ: dict[str, str] | None = None) -> int:
    fetch = tmp_path / "fetch.json"
    fetch.write_text(json.dumps(_summary()), encoding="utf-8")
    return ri.main(
        [
            "--work-dir",
            str(tmp_path / "w"),
            "--local-store",
            str(bucket),
            "--built-dir",
            str(_built(tmp_path)),
            "--fetch-summary",
            str(fetch),
            "--summary-out",
            str(tmp_path / "summary.json"),
            *extra,
        ],
        environ=environ or {},
    )


def test_master_only_guard_alone_refuses_a_bucket_publish_and_never_builds_a_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every other argument is valid (real fetch summary, git sha), so only the guard can refuse."""
    fetch = tmp_path / "fetch.json"
    fetch.write_text(json.dumps(_summary()), encoding="utf-8")
    built: list[str] = []

    class _Sentinel(Exception):
        pass

    def fake_gcs(name: str) -> None:
        built.append(name)
        raise _Sentinel  # stops main right after the guard, offline

    monkeypatch.setattr(rs, "GcsBuildStore", fake_gcs)
    argv = [
        "--work-dir", str(tmp_path / "w"), "--bucket", "b", "--publish", "--git-sha", "x",
        "--built-dir", str(tmp_path), "--fetch-summary", str(fetch),
    ]  # fmt: skip
    rc = ri.main(argv, environ={"GITHUB_REF": "refs/heads/feature"})
    assert rc == ri.EXIT_USAGE and built == []
    assert "only runs on refs/heads/master" in capsys.readouterr().err
    # positive control: on master the guard lets it through to the store (the sentinel proves it)
    with pytest.raises(_Sentinel):
        ri.main(argv, environ={"GITHUB_REF": "refs/heads/master"})
    assert built == ["b"]


def test_a_dry_run_hands_run_refresh_a_read_only_store_and_a_publish_does_not(
    tmp_path: Path, bucket: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []

    def spy(**kw: Any) -> SimpleNamespace:
        seen.append((kw["publish"], kw["store"]))
        return SimpleNamespace(ok=True, exit_code=0)

    monkeypatch.setattr(ri, "run_refresh", spy)
    _cli(tmp_path, bucket, "--git-sha", "x")
    _cli(tmp_path, bucket, "--git-sha", "x", "--publish")
    (dry_publish, dry_store), (pub_publish, pub_store) = seen
    assert dry_publish is False and isinstance(dry_store, rs.ReadOnlyStore)
    with pytest.raises(rs.StoreError):  # and it really refuses writes, not just by type
        dry_store.create_build(tmp_path, "20261201T000000Z")
    assert pub_publish is True and isinstance(pub_store, rs.LocalBuildStore)


def test_cli_refuses_a_bucket_publish_outside_master_and_writes_no_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A VALID fetch summary (the old nonexistent path made this refuse for the wrong reason) and a
    # store constructor that must never run: only the master-only guard can produce this result.
    (tmp_path / "f.json").write_text(json.dumps(_summary()), encoding="utf-8")

    def no_store(name: str) -> None:
        raise AssertionError("a store was built for a refused publish")

    monkeypatch.setattr(rs, "GcsBuildStore", no_store)
    rc = ri.main(
        [
            "--work-dir",
            str(tmp_path / "w"),
            "--bucket",
            "b",
            "--publish",
            "--git-sha",
            "x",
            "--built-dir",
            str(tmp_path),
            "--fetch-summary",
            str(tmp_path / "f.json"),
        ],
        environ={"GITHUB_REF": "refs/heads/feature"},
    )
    assert rc == ri.EXIT_USAGE


def test_cli_dry_run_is_default_and_writes_the_summary_json(tmp_path: Path, bucket: Path) -> None:
    rc = _cli(tmp_path, bucket, "--git-sha", "x")
    data = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert rc == 0 and data["ok"] is True and data["dry_run"] is True and data["published"] is False
    assert _ids(bucket) == [PREV_ID]


def test_cli_writes_the_summary_even_on_failure(tmp_path: Path, bucket: Path) -> None:
    (bucket / "builds" / PREV_ID / "build_manifest.json").write_text("{not json", encoding="utf-8")
    rc = _cli(tmp_path, bucket, "--git-sha", "x")
    data = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert rc == ri.EXIT_VALIDATE and data["ok"] is False
    assert data["failure"]["stage"] == "previous" and data["published"] is False


def test_cli_requires_a_git_sha(tmp_path: Path, bucket: Path) -> None:
    assert _cli(tmp_path, bucket) == ri.EXIT_USAGE


def test_cli_unreadable_fetch_summary_is_a_usage_error(tmp_path: Path, bucket: Path) -> None:
    rc = ri.main(
        [
            "--work-dir",
            str(tmp_path / "w"),
            "--local-store",
            str(bucket),
            "--git-sha",
            "x",
            "--built-dir",
            str(tmp_path),
            "--fetch-summary",
            str(tmp_path / "missing.json"),
        ],
        environ={},
    )
    assert rc == ri.EXIT_USAGE and _ids(bucket) == [PREV_ID]


def test_registry_has_the_38_refreshable_stores_the_tests_assume() -> None:
    assert len(REFRESHABLE) == 38 and all(STORE_REGISTRY[s].refresh_enabled for s in REFRESHABLE)


@pytest.mark.parametrize("extra", [["--publish"], []])
def test_the_hugging_face_copy_is_for_dry_runs_and_needs_the_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], extra: list[str]
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    args = ["--work-dir", str(tmp_path), "--hf", "--built-dir", str(tmp_path), "--fetch-summary", str(tmp_path / "f.json"), *extra]
    assert ri.main(args, {"GITHUB_SHA": "a" * 40, "GITHUB_REF": "refs/heads/master"}) == ri.EXIT_USAGE
    assert ("can be written" if extra else "HF_TOKEN is missing") in capsys.readouterr().err
