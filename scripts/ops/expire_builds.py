"""Index-build retention: mark old builds for the bucket lifecycle rule (Wave 1b V3(c), part B).

    python scripts/ops/expire_builds.py --bucket <name> --service-json service.json \
        --revisions-dir revs/ [--keep 3] [--apply --project P --region R --service S]

Runs ONLY after a successful rollout (new build serving 100 %, post-shift check passed). It never
deletes anything: the publisher identity has no ``storage.objects.delete``. For every build that is
(a) not among the ``keep`` newest and (b) not referenced by any Cloud Run revision, it sets
``customTime = now`` on the build's objects. The bucket lifecycle rule then deletes objects under
``builds/`` whose ``daysSinceCustomTime >= 1``. Without ``--apply`` it prints the plan and writes
nothing (the store is wrapped read-only). Bucket soft delete is OFF (zero-cost rule, architect
decision 2026-12-20): this reference rule plus the 1-day delay is the whole protection.

A build is "referenced" when ANY existing revision of the service (every revision supplied,
whatever its traffic, tag, readiness or age) or the service TEMPLATE (what the next code deploy
inherits) names it: in ``INDEX_BUILD_ID`` or in any other env value that contains a build id
(e.g. ``INDEX_STORE_URI=gs://<bucket>/builds/<id>/``), in ANY container (init containers
included), not only the first. Fail closed: an empty revision list, a revision named in
``status.traffic`` that is missing from the list, malformed JSON, or ``valueFrom``/``envFrom`` on a
variable that could name a build (its value is unknowable) all exit non-zero with nothing marked.

Re-check: the snapshot files are only a plan. With ``--apply``, immediately before EACH
``customTime`` write the service and the full revision list are fetched again (Cloud Run Admin API,
Knative v1 endpoint, with the deployer's access token from the environment; the publisher
identity cannot read Cloud Run) and a build the fresh data references is skipped. A failed or empty
fresh fetch stops marking at once (exit non-zero, the remaining builds are reported as skipped).

Safety net (verifier MED-2): a build that ALREADY carries a ``customTime`` on any object but is
referenced (snapshot or the fresh read) is on the lifecycle rule's delete path. It is reported in
``marked_but_referenced``; with ``--apply`` its ``customTime`` is moved FORWARD to 2100-01-01 (GCS
allows customTime only to increase, never to be removed or lowered; ``daysSinceCustomTime >= 1``
then never matches) and the run exits ``EXIT_MARKED_REFERENCED`` so the ``alert`` job raises an
issue. A rescued build is retained until an owner cleans it up by hand; it is not reported again.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Collection, Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

sys.path.insert(0, str(Path(__file__).resolve().parent))
import refresh_store as rs  # noqa: E402

PIN_ENV = "INDEX_BUILD_ID"
# Variables the app reads to find a build (api/main.py, src/retrieval/pinned_build.py): a valueFrom
# on one of these hides the build id, so the revision cannot be judged and the run fails closed.
WATCHED_ENV = frozenset({PIN_ENV, "INDEX_STORE_URI"})
TOKEN_ENV_DEFAULT = "RUN_ACCESS_TOKEN"  # noqa: S105 - the NAME of an env var, not a secret
DEFAULT_KEEP = 3
HTTP_TIMEOUT_S = 30
MAX_PAGES = 100
EXIT_OK, EXIT_USAGE, EXIT_INPUT, EXIT_STORE, EXIT_MARKED_REFERENCED = 0, 2, 3, 4, 5
# Rescue target: far enough that ``daysSinceCustomTime >= 1`` can never match. GCS lets customTime
# only increase, so a rescued build stays until an owner cleans it up by hand.
FAR_FUTURE = datetime(2100, 1, 1, tzinfo=timezone.utc)

RunState = tuple[dict[str, Any], dict[str, dict[str, Any]]]
HttpGet = Callable[[str, Mapping[str, str]], Any]


class InputError(Exception):
    """Service or revision JSON is missing or malformed (fail closed)."""


class FetchError(InputError):
    """The fresh Cloud Run read failed (message never contains the access token)."""


class RunFetcher(Protocol):
    """Reads the service and EVERY revision from Cloud Run (injectable; tests use fakes)."""

    def fetch(self) -> RunState:
        """``(service JSON, {revision name: revision JSON})``; raises ``FetchError``."""
        ...


def select_builds_to_expire(
    builds: Iterable[str], referenced: Collection[str], keep: int = DEFAULT_KEEP
) -> list[str]:
    """Build ids to mark for expiry: everything except the ``keep`` newest and the referenced.

    Ids are UTC timestamps, so the lexicographic order is the time order. Strings that are not
    build ids are never returned (they are not ours to touch). The result is ascending.

    Raises:
        ValueError: ``keep`` < 1 (the newest build is never expirable).
    """
    if keep < 1:
        raise ValueError("keep must be at least 1")
    valid = sorted({b for b in builds if rs.BUILD_ID_RE.fullmatch(b)})
    protected = set(valid[-keep:]) | set(referenced)
    return [b for b in valid if b not in protected]


def without_marked(expire: Iterable[str], marked: Collection[str]) -> list[str]:
    """Drop builds that already carry a ``customTime``.

    Re-marking on every run would push their expiry back each day and they would never be
    deleted (found by the simulation test): a build is marked once, the lifecycle rule does the rest.
    """
    return [b for b in expire if b not in marked]


def pin_of(spec: Mapping[str, Any]) -> str | None:
    """``INDEX_BUILD_ID`` of the FIRST container only (a lookup helper; protection uses ``spec_builds``)."""
    containers = spec.get("containers") or []
    for env in (containers[0].get("env") or []) if containers else []:
        if env.get("name") == PIN_ENV:
            value = env.get("value")
            return value if isinstance(value, str) and rs.BUILD_ID_RE.fullmatch(value) else None
    return None


def _as_list_of_objects(value: Any, what: str) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(v, dict) for v in value):
        raise InputError(f"{what} is not a list of objects")
    return value


def spec_builds(spec: Any, where: str) -> set[str]:
    """Build ids named by ANY container of a revision spec or a template spec.

    Every env value is searched for a build id (``INDEX_BUILD_ID`` itself, but also e.g.
    ``INDEX_STORE_URI=gs://<bucket>/builds/<id>/``), in ``containers`` and ``initContainers``.

    Raises:
        InputError: the spec is not shaped as expected, a container uses ``envFrom``, or a variable
            that could name a build (``WATCHED_ENV``) takes its value from ``valueFrom``.
    """
    if not isinstance(spec, dict):
        raise InputError(f"{where}: spec is not an object")
    # A real revision/template always has containers, and its first (serving) container always has
    # env vars. A stub such as {"spec": {}} is a truncated list item: reading it as "references
    # nothing" would silently drop the protection of the build it really pins.
    containers = _as_list_of_objects(spec.get("containers"), f"{where}: containers")
    if not containers:
        raise InputError(f"{where}: no containers (truncated or stub JSON)")
    for i, container in enumerate(containers):
        env_list = container.get("env")
        if not isinstance(env_list, list) or (i == 0 and not env_list):
            raise InputError(f"{where}: container {i} has no usable env list (truncated or stub)")
    found: set[str] = set()
    for key in ("containers", "initContainers"):
        for container in _as_list_of_objects(spec.get(key), f"{where}: {key}"):
            if container.get("envFrom"):
                raise InputError(f"{where}: envFrom hides env values (cannot rule out a build)")
            for env in _as_list_of_objects(container.get("env"), f"{where}: env"):
                if env.get("valueFrom") is not None:
                    if env.get("name") in WATCHED_ENV:
                        raise InputError(f"{where}: {env.get('name')} uses valueFrom (unknowable)")
                    continue
                value = env.get("value")
                if isinstance(value, str):
                    found.update(rs.BUILD_ID_RE.findall(value))
    return found


def referenced_build_ids(
    service: Mapping[str, Any], revisions: Mapping[str, Mapping[str, Any]]
) -> set[str]:
    """Build ids named by every supplied revision (any traffic/tag/age) and the service template.

    Raises:
        InputError: ``revisions`` is empty, a revision in ``status.traffic`` (percent > 0 or
            tagged) has no JSON in ``revisions``, the service has no ``status.traffic``, or any
            JSON is malformed (see ``spec_builds``).
    """
    if not revisions:
        raise InputError("revision list is empty (would read as 'nothing is referenced')")
    traffic = (service.get("status") or {}).get("traffic")
    if not isinstance(traffic, list) or not all(isinstance(t, dict) for t in traffic):
        raise InputError("service JSON has no usable status.traffic")
    latest_ready = (service.get("status") or {}).get("latestReadyRevisionName")
    for entry in traffic:
        if not ((entry.get("percent") or 0) > 0 or entry.get("tag")):
            continue
        name = entry.get("revisionName") or (latest_ready if entry.get("latestRevision") else None)
        if not name or name not in revisions:
            raise InputError(f"no revision JSON for traffic entry {name or entry!r}")
    found: set[str] = set()
    # Every supplied revision counts, including all traffic-bearing ones above.
    for name, rev in revisions.items():
        if not isinstance(rev, dict):
            raise InputError(f"revision {name} is not an object")
        spec = rev.get("spec")
        found |= spec_builds({} if spec is None else spec, f"revision {name}")
    template = ((service.get("spec") or {}).get("template") or {}).get("spec")
    found |= spec_builds({} if template is None else template, "service template")
    return found


def load_revisions(directory: Path) -> dict[str, dict[str, Any]]:
    """``<name>.json`` files of ``gcloud run revisions describe --format=json`` keyed by name."""
    out: dict[str, dict[str, Any]] = {}
    for path in sorted(directory.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise InputError(f"unreadable revision JSON {path.name}") from exc
        if not isinstance(data, dict):
            raise InputError(f"revision JSON {path.name} is not an object")
        out[path.stem] = data
    return out


def _urlopen_json(url: str, headers: Mapping[str, str]) -> Any:
    """GET ``url`` and parse the JSON body; errors carry the status/class only, never the token."""
    request = urllib.request.Request(url, headers=dict(headers))  # noqa: S310 - fixed https host
    try:
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_S) as resp:  # noqa: S310
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise FetchError(f"Cloud Run API returned HTTP {exc.code}") from None
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise FetchError(f"Cloud Run API request failed ({type(exc).__name__})") from None


class KnativeRunFetcher:
    """Service + all revisions through the Cloud Run Admin API (Knative v1), following pages.

    Same JSON shape as ``gcloud run services describe`` / ``revisions list --format=json``. The
    access token travels only in the ``Authorization`` header and is never logged or put in an error.
    """

    def __init__(
        self,
        project: str,
        region: str,
        service: str,
        token: str,
        *,
        http_get: HttpGet | None = None,
    ) -> None:
        ns = f"https://{region}-run.googleapis.com/apis/serving.knative.dev/v1/namespaces/{project}"
        self._service_url = f"{ns}/services/{service}"
        self._revisions_url = f"{ns}/revisions"
        self._selector = f"serving.knative.dev/service={service}"
        self._headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
        self._get = http_get or _urlopen_json

    def fetch(self) -> RunState:
        """The service JSON and every revision, keyed by name (``metadata.continue`` followed)."""
        service = self._get(self._service_url, self._headers)
        if not isinstance(service, dict):
            raise FetchError("service response is not an object")
        revisions: dict[str, dict[str, Any]] = {}
        token: str | None = None
        seen: set[str] = set()
        for _ in range(MAX_PAGES):
            query = {"labelSelector": self._selector}
            if token:
                query["continue"] = token
            url = f"{self._revisions_url}?{urllib.parse.urlencode(query)}"
            page = self._get(url, self._headers)
            if not isinstance(page, dict):
                raise FetchError("revision list response is not an object")
            for item in _items(page):
                revisions[item["metadata"]["name"]] = item
            token = (page.get("metadata") or {}).get("continue") or None
            if not token:
                return service, revisions
            if token in seen:
                raise FetchError("revision list pagination did not advance")
            seen.add(token)
        raise FetchError(f"revision list exceeds {MAX_PAGES} pages")


def _items(page: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The revisions of one page; every item must carry ``metadata.name``."""
    items = page.get("items")
    if items is None:
        return []
    if not isinstance(items, list):
        raise FetchError("revision list items is not a list")
    for item in items:
        name = ((item or {}).get("metadata") or {}).get("name") if isinstance(item, dict) else None
        if not isinstance(name, str) or not name:
            raise FetchError("a listed revision has no metadata.name")
    return items


def plan(
    store: rs.BuildStore,
    service: Mapping[str, Any],
    revisions: Mapping[str, Mapping[str, Any]],
    keep: int = DEFAULT_KEEP,
) -> dict[str, Any]:
    """Compute what would be expired (complete builds only: a half upload is never counted)."""
    complete = [b for b in store.list_build_ids() if rs.MANIFEST_NAME in store.list_objects(b)]
    referenced = referenced_build_ids(service, revisions)
    selected = select_builds_to_expire(complete, referenced, keep)
    marked = {b for b in selected if store.custom_time_of(b) is not None}
    # A referenced build that already carries ANY customTime (one object is enough: the lifecycle
    # rule is per object) is on the delete path although a revision pins it (verifier MED-2).
    marked_but_referenced = marked_and_referenced(store, referenced)
    return {
        "builds": complete,
        "keep_newest": complete[-keep:],
        "referenced": sorted(referenced),
        "expire": without_marked(selected, marked),  # newly marked by this run
        "already_marked": sorted(marked),  # waiting for the lifecycle rule
        "marked_but_referenced": marked_but_referenced,  # --apply rescues these, exit non-zero
    }


def marked_and_referenced(store: rs.BuildStore, referenced: Collection[str]) -> list[str]:
    """Referenced builds with ANY object whose ``customTime`` is before ``FAR_FUTURE``.

    A build already rescued (every marked object at ``FAR_FUTURE``) is safe and not reported again,
    so a rescued build that stays referenced does not fail the job every day.
    """
    return [b for b in on_delete_path(store) if b in referenced]


def on_delete_path(store: rs.BuildStore) -> list[str]:
    """Builds with ANY object whose ``customTime`` is before ``FAR_FUTURE`` (lifecycle will match)."""
    return sorted(
        b
        for b in store.list_build_ids()
        if any(t is not None and t < FAR_FUTURE for t in store.object_custom_times(b).values())
    )


def rescue_marked_referenced(
    store: rs.BuildStore, snapshot_hits: list[str], fetcher: RunFetcher
) -> dict[str, Any]:
    """Move ``customTime`` forward to ``FAR_FUTURE`` on every referenced, already marked build.

    ``snapshot_hits`` come from the plan; the fresh Cloud Run state may add builds referenced since
    (one extra read). A failed fresh read does NOT stop the rescue (the snapshot already proves the
    reference): it is only reported in ``rescue_error``. customTime can only increase, so the
    marking is permanent: the build is kept until an owner cleans it up manually. A failed write is
    recorded in ``rescue_failed`` and the other builds are still rescued.
    """
    hits = set(snapshot_hits)
    out: dict[str, Any] = {"rescued": {}, "rescue_failed": {}, "rescue_error": None}
    if not hits and not on_delete_path(store):
        return out  # nothing is marked anywhere: no fresh read needed
    try:
        service, revisions = fetcher.fetch()
        fresh = referenced_build_ids(service, revisions)
        hits |= set(marked_and_referenced(store, fresh))
    except InputError as exc:
        out["rescue_error"] = f"fresh re-check failed ({exc}); rescued the snapshot's builds only"
    for build in sorted(hits):
        _rescue_one(store, build, out)
    return out


def _rescue_one(store: rs.BuildStore, build: str, out: dict[str, Any]) -> None:
    """Rescue one build into ``out["rescued"]``; a failed write goes to ``out["rescue_failed"]``."""
    try:
        out["rescued"][build] = store.extend_custom_time(build, FAR_FUTURE)
    except Exception as exc:  # noqa: BLE001 - google exceptions are imported lazily; alerted in main
        out["rescue_failed"][build] = f"{type(exc).__name__}: {exc}"


def mark_with_recheck(
    store: rs.BuildStore, candidates: list[str], fetcher: RunFetcher, now: datetime
) -> dict[str, Any]:
    """Set ``customTime`` per build, re-reading Cloud Run immediately before each write.

    Per build (not once per run) so the window between "checked" and "marked" is one API round
    trip; a handful of builds a day makes the extra reads negligible. A build the fresh data
    references is skipped; if it is nevertheless on the delete path (partly marked) it is also
    returned in ``referenced_on_delete_path``. If a fresh read fails or is unusable nothing further
    is marked and the remaining builds are returned in ``skipped_unchecked`` with ``error`` set.
    """
    out: dict[str, Any] = {
        "marked": {},
        "referenced_on_delete_path": [],
        "skipped_referenced": [],
        "skipped_unchecked": [],
        "error": None,
    }
    for i, build in enumerate(candidates):
        try:
            service, revisions = fetcher.fetch()
            fresh = referenced_build_ids(service, revisions)
        except InputError as exc:  # includes FetchError: fail closed, mark nothing more
            out["error"] = f"re-check failed ({exc}); no further builds marked"
            out["skipped_unchecked"] = candidates[i:]
            return out
        if build in fresh:
            out["skipped_referenced"].append(build)
            times = store.object_custom_times(build).values()
            if any(t is not None and t < FAR_FUTURE for t in times):
                out["referenced_on_delete_path"].append(build)
            continue
        out["marked"][build] = store.set_custom_time(build, now)
    return out


def main(
    argv: list[str] | None = None,
    *,
    store: rs.BuildStore | None = None,
    fetcher: RunFetcher | None = None,
) -> int:
    """CLI entry point (``store`` and ``fetcher`` are injectable for tests)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--service-json", type=Path, required=True)
    ap.add_argument("--revisions-dir", type=Path, required=True)
    ap.add_argument("--keep", type=int, default=DEFAULT_KEEP)
    ap.add_argument("--apply", action="store_true", help="set customTime (default: plan only)")
    ap.add_argument("--project", help="GCP project of the service (re-check, with --apply)")
    ap.add_argument("--region", help="Cloud Run region (re-check, with --apply)")
    ap.add_argument("--service", help="Cloud Run service name (re-check, with --apply)")
    ap.add_argument(
        "--token-env",
        default=TOKEN_ENV_DEFAULT,
        help="NAME of the env var holding the Cloud Run read token (never a command-line value)",
    )
    args = ap.parse_args(argv)
    if args.keep < 1:
        print("REFUSED: --keep must be >= 1", file=sys.stderr)
        return EXIT_USAGE
    if args.apply and fetcher is None:
        token = os.environ.get(args.token_env, "")
        if not (token and args.project and args.region and args.service):
            print(
                "REFUSED: --apply needs --project, --region, --service and a token in the "
                f"environment variable named by --token-env ({args.token_env}) to re-check "
                "Cloud Run before marking",
                file=sys.stderr,
            )
            return EXIT_USAGE
        fetcher = KnativeRunFetcher(args.project, args.region, args.service, token)
    try:
        service = json.loads(args.service_json.read_text(encoding="utf-8"))
        revisions = load_revisions(args.revisions_dir)
        base: rs.BuildStore = store if store is not None else rs.GcsBuildStore(args.bucket)
        result = plan(base if args.apply else rs.ReadOnlyStore(base), service, revisions, args.keep)
        if fetcher is not None and args.apply:
            # Rescue first (most urgent), then the normal marking.
            result.update(rescue_marked_referenced(base, result["marked_but_referenced"], fetcher))
            result.update(
                mark_with_recheck(base, result["expire"], fetcher, datetime.now(timezone.utc))
            )
            late = result.pop("referenced_on_delete_path")
            result["marked_but_referenced"] = sorted({*result["marked_but_referenced"], *late})
            for build in late:
                _rescue_one(base, build, result)
    except (InputError, OSError, ValueError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return EXIT_INPUT
    except rs.StoreError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_STORE
    print(json.dumps(result, indent=2, sort_keys=True))
    failed = result.get("rescue_failed")
    if failed:
        print(
            f"ALERT: rescue FAILED, referenced build(s) may still be deleted: {failed}; "
            "an owner must act now",
            file=sys.stderr,
        )
    if result.get("error"):
        print(f"REFUSED: {result['error']}", file=sys.stderr)
        return EXIT_INPUT
    if failed:
        return EXIT_MARKED_REFERENCED
    if result.get("rescue_error") and on_delete_path(base):
        # The fresh read failed, so a reference to a marked build cannot be ruled out: alert.
        print(
            f"ALERT: {result['rescue_error']}; builds on the delete path: {on_delete_path(base)}",
            file=sys.stderr,
        )
        return EXIT_MARKED_REFERENCED
    if result["marked_but_referenced"] or result.get("rescued"):
        # Fails the job so the `alert` job raises an issue: a pinned build was on the delete path.
        print(
            "ALERT: build(s) referenced by a revision carried a customTime: "
            f"{sorted(set(result['marked_but_referenced']) | set(result.get('rescued') or {}))}"
            + (" (rescued: customTime moved to 2100, owner must clean up by hand)" if args.apply else ""),
            file=sys.stderr,
        )
        return EXIT_MARKED_REFERENCED
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
