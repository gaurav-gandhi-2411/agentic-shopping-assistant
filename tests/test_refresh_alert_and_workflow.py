"""scripts/ops/refresh_alert.py lifecycle + static guards on .github/workflows/catalogue-refresh.yml.

Hermetic: a fake ``gh`` runner; the workflow is only parsed (actionlint is run separately, see
DEPLOY.md "Verifying the workflows without running them").
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import refresh_alert as ra  # noqa: E402

RUN = "https://github.com/o/r/actions/runs/1"
WF = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "catalogue-refresh.yml"
FAIL = {
    "stage": "fetch",
    "exit_code": 3,
    "build_id": None,
    "failure": {"stage": "fetch", "code": "too_few_fresh_stores", "message": "5/38 token=abc"},
    "stores": [{"slug": "libas", "status": "challenge"}, {"slug": "fashor", "status": "ok"}],
}


class FakeGh:
    def __init__(self, open_issues: str = "", labels: str = "prod-alert") -> None:
        self.open_issues, self.labels = open_issues, labels
        self.calls: list[tuple[list[str], str | None]] = []

    def __call__(self, args: list[str], stdin: str | None = None) -> str:
        self.calls.append((args, stdin))
        if args[:2] == ["issue", "list"]:
            return self.open_issues
        if args[:2] == ["label", "list"]:
            return self.labels
        return ""

    def verbs(self) -> list[str]:
        return [" ".join(a[:2]) for a, _ in self.calls]


def test_failure_with_no_open_issue_creates_one_with_the_prod_alert_label() -> None:
    gh = FakeGh()
    action = ra.apply("o/r", "failure", FAIL, RUN, runner=gh)
    assert action.kind == "create" and "issue create" in gh.verbs()
    create = next(c for c in gh.calls if c[0][:2] == ["issue", "create"])
    assert "prod-alert" in create[0] and ra.ALERT_TITLE in create[0]
    body = create[1] or ""
    assert "too_few_fresh_stores" in body and "libas=challenge" in body and "fashor" not in body


def test_missing_label_is_created_before_the_issue() -> None:
    gh = FakeGh(labels="bug")
    ra.apply("o/r", "failure", FAIL, RUN, runner=gh)
    assert gh.verbs().index("label create") < gh.verbs().index("issue create")


def test_failure_with_an_open_issue_comments_instead_of_duplicating() -> None:
    gh = FakeGh(open_issues=f"7\t{ra.ALERT_TITLE}\n")
    assert ra.apply("o/r", "failure", FAIL, RUN, runner=gh).kind == "comment"
    assert "issue create" not in gh.verbs()


def test_success_closes_the_open_issue_and_otherwise_does_nothing() -> None:
    gh = FakeGh(open_issues=f"7\t{ra.ALERT_TITLE}\n")
    assert ra.apply("o/r", "success", {}, RUN, runner=gh).kind == "close"
    assert "issue close" in gh.verbs()
    gh2 = FakeGh()
    assert ra.apply("o/r", "success", {}, RUN, runner=gh2).kind == "none"
    assert gh2.verbs() == ["issue list"]


def test_other_prod_alert_issues_are_never_touched() -> None:
    gh = FakeGh(open_issues="3\tStyleMaitri prod canary is failing\n9\tsomething else\n")
    assert ra.apply("o/r", "success", {}, RUN, runner=gh).kind == "none"
    assert ra.apply("o/r", "failure", FAIL, RUN, runner=gh).kind == "create"


def test_missing_or_corrupt_summary_still_alerts(tmp_path: Path) -> None:
    assert ra.load_summary(None) == {} and ra.load_summary(tmp_path / "nope.json") == {}
    bad = tmp_path / "s.json"
    bad.write_text("{oops", encoding="utf-8")
    assert ra.load_summary(bad) == {}
    gh = FakeGh()
    ra.apply("o/r", "failure", {}, RUN, runner=gh)
    create = next(c for c in gh.calls if c[0][:2] == ["issue", "create"])
    assert "no summary produced" in (create[1] or "")


def test_failed_jobs_are_listed_but_only_as_plain_job_names() -> None:
    assert "`preflight,rollout`" in ra.build_body({}, RUN, "x", "preflight,rollout")
    assert "Failed job" not in ra.build_body({}, RUN, "x", "rollout`; curl evil")  # not a job list
    assert "Failed job" not in ra.build_body({}, RUN, "x", "")


def test_the_secret_like_text_in_the_detail_is_redacted() -> None:
    body = ra.build_body(
        {"failure": {"stage": "build", "code": "build_failed", "message": "token=" + "x" * 20}},
        RUN,
        "x",
    )
    assert "x" * 20 not in body and "[redacted]" in body


# --- the refused-sitemap-drop issue (own fixed title, same lifecycle) ----------------------

ISSUE_BODY = "1 store(s) kept their rows because the sitemap drop was refused."


def test_refused_drop_creates_one_issue_with_its_own_title_and_label() -> None:
    gh = FakeGh()
    action = ra.apply(
        "o/r", "failure", {}, RUN, runner=gh, title=ra.SITEMAP_TITLE, body=ISSUE_BODY
    )
    assert action.kind == "create"
    create = next(c for c in gh.calls if c[0][:2] == ["issue", "create"])
    assert ra.SITEMAP_TITLE in create[0] and "prod-alert" in create[0]
    assert create[1] == ISSUE_BODY


def test_refused_drop_comments_on_the_open_issue_and_ignores_the_refresh_failure_issue() -> None:
    gh = FakeGh(open_issues=f"4\t{ra.ALERT_TITLE}\n7\t{ra.SITEMAP_TITLE}\n")
    action = ra.apply(
        "o/r", "failure", {}, RUN, runner=gh, title=ra.SITEMAP_TITLE, body=ISSUE_BODY
    )
    assert (action.kind, action.numbers) == ("comment", (7,))
    assert "issue create" not in gh.verbs()


def test_a_clean_run_closes_only_the_refused_drop_issue() -> None:
    gh = FakeGh(open_issues=f"4\t{ra.ALERT_TITLE}\n7\t{ra.SITEMAP_TITLE}\n")
    action = ra.apply("o/r", "success", {}, RUN, runner=gh, title=ra.SITEMAP_TITLE)
    assert (action.kind, action.numbers) == ("close", (7,))
    close = next(c for c in gh.calls if c[0][:2] == ["issue", "close"])
    assert close[0][2] == "7"


def test_cli_issue_json_rejects_a_forged_title_or_empty_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Any] = []
    monkeypatch.setattr(ra, "apply", lambda *a, **k: calls.append((a, k)))
    bad = tmp_path / "issue.json"
    for payload in ('{"title": "something else", "body": "x"}', '{"title": "%s", "body": " "}' % ra.SITEMAP_TITLE, "{oops"):
        bad.write_text(payload, encoding="utf-8")
        argv = ["--repo", "o/r", "--run-url", RUN, "--issue-json", str(bad), "--outcome", "failure"]
        assert ra.main(argv) == 1
    assert calls == []  # nothing reached GitHub


def test_cli_issue_json_passes_the_rendered_title_and_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def fake_apply(*args: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        return ra.canary.IssueAction("create")

    monkeypatch.setattr(ra, "apply", fake_apply)
    f = tmp_path / "issue.json"
    f.write_text('{"title": "%s", "body": "rows token=%s"}' % (ra.SITEMAP_TITLE, "x" * 20), encoding="utf-8")
    argv = ["--repo", "o/r", "--run-url", RUN, "--issue-json", str(f), "--outcome", "failure"]
    assert ra.main(argv) == 0
    assert seen["title"] == ra.SITEMAP_TITLE and "x" * 20 not in seen["body"]  # redacted
    # success does not need the file at all
    seen.clear()
    argv = ["--repo", "o/r", "--run-url", RUN, "--issue-json", str(tmp_path / "gone.json"), "--outcome", "success"]
    assert ra.main(argv) == 0 and seen["title"] == ra.SITEMAP_TITLE and "body" not in seen


# --- static guards on the workflow ---------------------------------------------------------


@pytest.fixture(scope="module")
def wf() -> dict[str, Any]:
    data = yaml.safe_load(WF.read_text(encoding="utf-8"))
    data["on"] = data.pop(True, data.get("on"))  # PyYAML reads the bare key `on` as True
    return data


def _as_list(x: Any) -> list[str]:
    return [x] if isinstance(x, str) else list(x)


def _runs(job: dict[str, Any]) -> str:
    return "\n".join(s.get("run", "") for s in job["steps"])


def test_workflow_has_no_default_permissions_and_least_privilege_per_job(wf: dict[str, Any]) -> None:
    assert wf["permissions"] == {}
    jobs = wf["jobs"]
    assert jobs["build"]["permissions"] == {"contents": "read", "actions": "read"}  # no cloud identity
    assert jobs["publish"]["permissions"] == {"contents": "read", "id-token": "write"}
    assert jobs["seed"]["permissions"] == {"contents": "read"}  # no cloud identity: it reads the Hugging Face copy
    assert jobs["alert"]["permissions"] == {"contents": "read", "issues": "write"}
    holders = [n for n, j in jobs.items() if "issues" in (j.get("permissions") or {})]
    assert holders == ["rollout", "evidence-alert", "alert"]  # rollout only forwards it to the revision-count job


def test_workflow_never_cancels_a_running_refresh_and_has_no_schedule(wf: dict[str, Any]) -> None:
    assert wf["concurrency"] == {"group": "catalogue-refresh", "cancel-in-progress": False}
    assert list(wf["on"]) == ["workflow_dispatch"]  # daily schedule is a later PR


def test_publish_input_defaults_to_false_and_embedder_to_real(wf: dict[str, Any]) -> None:
    inputs = wf["on"]["workflow_dispatch"]["inputs"]
    assert inputs["publish"]["default"] is False and inputs["publish"]["type"] == "boolean"
    assert inputs["embedder"]["default"] == "real"
    assert inputs["requests_per_store"]["default"] == "60"
    assert inputs["min_gap_s"]["default"] == "2.0"


def test_build_job_holds_no_cloud_identity_and_never_publishes(wf: dict[str, Any]) -> None:
    build = wf["jobs"]["build"]
    assert not any("auth@" in s.get("uses", "") for s in build["steps"])
    runs = _runs(build)
    assert "--publish" not in runs and "refresh_index.py" not in runs
    assert "gcloud" not in runs and "gsutil" not in runs
    # the publish=true guards run before anything is fetched
    validate = next(s for s in build["steps"] if s.get("name") == "Validate inputs")["run"]
    assert "refs/heads/master" in validate and "embedder=real" in validate and "stores must be empty" in validate
    # publishing stays off until a published build also reaches the copy the next run starts from
    assert "publish=true is switched off" in validate


def test_publish_flag_only_when_publish_input_is_true_and_bucket_only_on_master(
    wf: dict[str, Any],
) -> None:
    job = wf["jobs"]["publish"]
    run = next(s for s in job["steps"] if s.get("id") == "run")["run"]
    assert '"$DO_PUBLISH" = "true"' in run and "FLAGS+=(--publish)" in run
    assert run.index("FLAGS+=(--publish)") < run.index("refresh_index.py")
    assert '"$GITHUB_REF" = "refs/heads/master"' in run and "--local-store" in run  # branch: no cloud
    auth = next(s for s in job["steps"] if s.get("id") == "auth")
    assert auth["if"] == "inputs.publish == true && github.ref == 'refs/heads/master'"
    assert run.index('--bucket "$BUCKET"') < run.index("elif") < run.index("STORE=(--hf)")  # a dry run: no bucket


def test_missing_publisher_identity_fails_clearly_and_never_falls_back(wf: dict[str, Any]) -> None:
    for name in ("publish",):
        steps = wf["jobs"][name]["steps"]
        auth = next(s for s in steps if s.get("id") == "auth")
        assert auth["with"]["service_account"] == "${{ env.PUBLISHER_SA }}"
        fail = next(s for s in steps if "never falls back" in s.get("run", ""))
        assert "steps.auth.outcome != 'success'" in fail["if"] and "exit 1" in fail["run"]
        assert "DEPLOYER_SA" not in str(steps)  # no second identity anywhere in these jobs
    assert "stylemaitri-index-publisher@" in wf["env"]["PUBLISHER_SA"]


def test_the_seed_comes_from_the_cache_or_hugging_face(wf: dict[str, Any]) -> None:
    steps = wf["jobs"]["seed"]["steps"]
    names = [s.get("name") or s["uses"] for s in steps]
    wanted = ["HF_TOKEN must be set (no fallback to Cloud Storage)", "Name the pinned index", "Restore the encrypted index from the Actions cache",
              "Decrypt the cached index", "Download the rest from Hugging Face", "Encrypt the index for the cache",
              "Save the encrypted index to the Actions cache",
              "Seed the previous state from the newest build, else the served legacy layout (read-only)"]  # fmt: skip
    assert [n for n in names if n in wanted] == wanted and names[0] == wanted[0]
    assert not any("continue-on-error" in s or "auth@" in s.get("uses", "") for s in steps)
    by = dict(zip(names, steps, strict=True))
    assert "seed_from_bucket.py --hf" in by[wanted[7]]["run"]
    ci = yaml.safe_load((WF.parent / "ci.yml").read_text(encoding="utf-8"))["jobs"]["eval"]["steps"]
    shared = next(s for s in ci if s.get("name") == wanted[2])["with"]
    assert by[wanted[2]]["with"] == by[wanted[6]]["with"] == shared  # one cache entry for both workflows
    assert {n for n, s in by.items() if "HF_TOKEN" in s.get("env", {})} == {wanted[i] for i in (0, 1, 3, 4, 5, 7)} | {"Encrypt the seed"}


def test_rollout_is_unreachable_without_publish_and_a_published_build(wf: dict[str, Any]) -> None:
    jobs = wf["jobs"]
    chain = {"preflight": {"publish"}, "rollout": {"publish", "preflight"}, "retain": {"publish", "rollout"}}
    for name, needs in chain.items():
        assert set(_as_list(jobs[name]["needs"])) == needs
    for name in ("preflight", "rollout"):
        cond = " ".join(jobs[name]["if"].split())
        assert "inputs.publish == true" in cond and "needs.publish.outputs.published == 'true'" in cond
    assert "refs/heads/master" in jobs["preflight"]["if"]


def test_large_drop_alert_is_rendered_in_build_and_opened_only_by_the_alert_job(
    wf: dict[str, Any],
) -> None:
    render = next(s for s in wf["jobs"]["build"]["steps"] if s.get("id") == "alert")["run"]
    assert "-m src.refresh.sitemap_alert --report out/report.json --out issue.json" in render
    alert = wf["jobs"]["alert"]
    assert "inputs.publish == true" in alert["if"]  # a rehearsal is not a production event
    run = next(s for s in alert["steps"] if s.get("name") == "Update prod-alert issues")["run"]
    assert "--issue-json state_dl/issue.json" in run and "R_BUILD" in run


def test_no_other_workflow_secret_is_read() -> None:
    text = WF.read_text(encoding="utf-8")
    # + the two read-only CI index reader secrets, forwarded to deploy.yml's index-preflight (MED-2)
    for allowed in (
        "secrets.GITHUB_TOKEN",
        "secrets.HF_TOKEN",  # the private copy of the index
        "secrets.GCP_DEPLOY_WIF_PROVIDER",
        "secrets.GCP_DEPLOY_SERVICE_ACCOUNT",
        "secrets.WIF_PROVIDER",
        "secrets.WIF_SERVICE_ACCOUNT",
    ):
        text = text.replace(allowed, "")
    assert "secrets." not in text and "inherit" not in text


def test_publish_runs_refuse_fake_state_and_unverified_prev_runs(wf: dict[str, Any]) -> None:
    steps = {s.get("name"): s for s in wf["jobs"]["build"]["steps"]}
    build = steps["Incremental build"]["run"]
    assert '[ "$PUBLISH" = "true" ]' in build and "--require-publishable" in build
    assert "$PUB_ARG" in build.split("incremental_build.py", 1)[1]
    export = steps["Export the state to the served build layout (no manifest yet)"]["run"]
    assert "--require-publishable" in export and "$PUB_ARG" in export
    prev = steps["Previous state"]["run"]
    assert 'master|Catalogue refresh' in prev and prev.index("master|Catalogue refresh") < prev.index("gh run download")


def test_a_refused_fetch_fails_its_own_step(wf: dict[str, Any]) -> None:
    """The fetch is piped into tee: without pipefail a refusal (exit 2) left the step green and the
    build failed later on a missing fetch.json."""
    step = next(s for s in wf["jobs"]["build"]["steps"] if str(s.get("name")).startswith("Fetch "))
    run = step["run"]
    assert "| tee fetch.md" in run and run.index("set -o pipefail") < run.index("delta_fetch.py")


def test_the_restarted_evidence_issue_keeps_its_own_title(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(ra, "apply", lambda *a, **kw: calls.append(kw) or ra.canary.IssueAction("create"))
    f = tmp_path / "issue.json"
    f.write_text('{"title": "%s", "body": "libas"}' % ra.sitemap_alert.RESTART_TITLE, encoding="utf-8")
    argv = ["--repo", "o/r", "--run-url", RUN, "--issue-json", str(f), "--outcome", "failure"]
    assert ra.main(argv) == 0
    assert (calls[0]["title"], calls[0]["body"]) == (ra.sitemap_alert.RESTART_TITLE, "libas")


def test_a_restart_opens_its_issue_in_every_master_run(wf: dict[str, Any]) -> None:
    """Also without a publish or a build: most runs that read evidence publish nothing."""
    build, job = wf["jobs"]["build"], wf["jobs"]["evidence-alert"]
    step = next(s for s in build["steps"] if str(s.get("name", "")).startswith("Evidence for large drops"))
    assert "--evidence drop-evidence.json --out evidence-issue.json" in step["run"]
    assert 'if [ -f evidence-issue.json ]; then echo "restarted=true" >> "$GITHUB_OUTPUT"; fi' in step["run"]
    assert build["outputs"]["evidence_restarted"] == "${{ steps.%s.outputs.restarted }}" % step["id"]
    upload = next(s for s in build["steps"] if (s.get("with") or {}).get("name") == "catalogue-refresh-evidence")
    assert "evidence-issue.json" in upload["with"]["path"]
    cond = " ".join(job["if"].split())
    assert "github.ref == 'refs/heads/master'" in cond and "needs.build.outputs.evidence_restarted == 'true'" in cond
    assert "publish" not in cond and "result" not in cond  # a later failure of the build must not hide it
    assert job["permissions"] == {"contents": "read", "issues": "write"}
    assert "--issue-json evidence_dl/evidence-issue.json" in job["steps"][-1]["run"]
