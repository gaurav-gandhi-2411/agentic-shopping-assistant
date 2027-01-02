"""Static + executed checks for the index-rollout wiring in deploy.yml and catalogue-refresh.yml.

Workflows cannot be run locally, so this does what can be done: parse them, assert the structural
properties the design depends on, and EXECUTE the pure-shell "Resolve commit to deploy" step with
bash against hostile ids. Hermetic: no network, no gcloud.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / ".github" / "workflows" / "deploy.yml"
REFRESH = ROOT / ".github" / "workflows" / "catalogue-refresh.yml"
SHA = "a" * 40


def _load(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["on"] = data.pop(True, data.get("on"))  # PyYAML reads the bare key `on` as True
    return data


@pytest.fixture(scope="module")
def deploy() -> dict[str, Any]:
    return _load(DEPLOY)


@pytest.fixture(scope="module")
def steps(deploy: dict[str, Any]) -> dict[str, dict[str, Any]]:
    job = deploy["jobs"]["deploy"]
    return {s.get("name") or s.get("id"): s for s in job["steps"]}


def _order(deploy: dict[str, Any]) -> list[str]:
    job = deploy["jobs"]["deploy"]
    return [s.get("name", "") for s in job["steps"]]


# --- deploy.yml ----------------------------------------------------------------------------


def test_deploy_accepts_index_build_id_from_dispatch_and_call(deploy: dict[str, Any]) -> None:
    for trigger in ("workflow_dispatch", "workflow_call"):
        inp = deploy["on"][trigger]["inputs"]["index_build_id"]
        assert inp["type"] == "string" and inp["default"] == "" and inp["required"] is False
    assert "workflow_run" in deploy["on"]  # ordinary deploys still follow CI


def test_update_env_vars_appears_only_in_rollout_branches(deploy: dict[str, Any]) -> None:
    job = deploy["jobs"]["deploy"]
    users = [s.get("name") for s in job["steps"] if "--update-env-vars" in s.get("run", "")]
    assert users == [
        "Deploy no-traffic tagged revision",
        "Restore the service template pin after a failed rollout (best effort)",
    ]
    deploy_run = next(s for s in job["steps"] if s.get("name") == users[0])["run"]
    # The pin joins the env list only inside the rollout guard; DISABLE_API_DOCS=true (#152) is
    # unconditional. One flag only: a repeated --update-env-vars keeps just the last.
    assert deploy_run.count("--update-env-vars") == 1
    guard = deploy_run.index('if [ "$MODE" = "rollout" ]')
    assert (
        guard
        < deploy_run.index("INDEX_BUILD_ID=${INDEX_ID}")
        < deploy_run.index("gcloud run deploy")
    )
    assert deploy_run.index('ENV_VARS="DISABLE_API_DOCS=true"') < guard
    assert deploy_run.index("gcloud run deploy") < deploy_run.index(
        '--update-env-vars "${ENV_VARS}"'
    )
    text = DEPLOY.read_text(encoding="utf-8")
    for flag in ("--set-env-vars", "--clear-env-vars", "--set-secrets", "--update-secrets"):
        assert flag not in text


def test_rollout_ships_no_new_code_but_a_code_deploy_still_requires_ci(
    steps: dict[str, dict[str, Any]],
) -> None:
    assert "mode == 'code'" in steps["Require successful CI for the target SHA (fail closed)"]["if"]
    assert "mode == 'code'" in steps["Build and push image (tag = full commit SHA)"]["if"]
    assert "mode == 'rollout'" in steps["Reuse the serving image (index rollout)"]["if"]
    # the freshness step must always run (every later step keys off its output)
    assert "if" not in steps["Skip if a newer commit is on master"]
    assert 'echo "stale=false"' in steps["Skip if a newer commit is on master"]["run"]


def test_parity_is_the_tested_script_with_the_expected_pin_in_rollout_mode(
    steps: dict[str, dict[str, Any]],
) -> None:
    run = steps["Assert new revision kept prod config"]["run"]
    assert "scripts/ops/check_parity.py rev-prev.json rev-new.json" in run
    assert '--expect-index-build-id "$INDEX_ID"' in run
    assert "diff -u" not in run and "view()" not in run  # the inline jq view is gone


def test_both_smokes_assert_the_pinned_build_in_rollout_mode(
    steps: dict[str, dict[str, Any]],
) -> None:
    tag = steps["Smoke test tag URL (liveness, /readyz, 1 /chat = 2 measured LLM calls)"]["run"]
    main = steps["Smoke test main URL (liveness + /readyz, no chat)"]["run"]
    assert '--expect-build-id "$INDEX_ID"' in tag and '--expect-build-id "$INDEX_ID"' in main
    assert "--no-chat" in main and "--no-chat" not in tag  # chat only on the tag URL, as before


def test_rollback_and_restore_ordering(deploy: dict[str, Any]) -> None:
    names = _order(deploy)
    i = {n: names.index(n) for n in names if n}
    rollback = i["Roll back to previous revision"]
    pin = i["Pin live and prev image tags (after a fully successful deploy)"]
    restore = i["Restore the service template pin after a failed rollout (best effort)"]
    assert i["Shift 100% traffic to new revision"] < rollback < pin < restore


def test_restore_runs_only_for_a_failed_rollout_and_is_best_effort(
    steps: dict[str, dict[str, Any]],
) -> None:
    s = steps["Restore the service template pin after a failed rollout (best effort)"]
    assert s["continue-on-error"] is True
    assert "job.status != 'success'" in s["if"] and "mode == 'rollout'" in s["if"]
    assert "--no-traffic" in s["run"]  # must never route traffic


def test_job_if_lets_a_scheduled_caller_roll_out_only_with_an_id_on_master(
    deploy: dict[str, Any],
) -> None:
    job = deploy["jobs"]["deploy"]
    cond = " ".join(job["if"].split())
    assert "inputs.index_build_id != '' && github.event_name == 'schedule'" in cond
    assert "github.ref == 'refs/heads/master'" in cond


def _resolve_script(steps: dict[str, dict[str, Any]]) -> str:
    return steps["Resolve commit to deploy"]["run"]


def _run_resolve(steps: dict[str, dict[str, Any]], tmp_path: Path, index_id: str):
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash not available")
    out = tmp_path / "out.txt"
    out.write_text("", encoding="utf-8")
    env = {
        **os.environ,
        "EVENT_NAME": "workflow_dispatch",
        "RUN_SHA": "",
        "DISPATCH_SHA": SHA,
        "INDEX_ID": index_id,
        "GITHUB_OUTPUT": str(out),
    }
    done = subprocess.run(  # noqa: S603
        [bash, "-c", _resolve_script(steps)], env=env, capture_output=True, text=True, check=False
    )
    return done.returncode, dict(
        line.split("=", 1) for line in out.read_text(encoding="utf-8").splitlines() if "=" in line
    )


def test_resolve_step_executed_code_mode(steps: dict[str, dict[str, Any]], tmp_path: Path) -> None:
    rc, out = _run_resolve(steps, tmp_path, "")
    assert rc == 0 and out["mode"] == "code" and out["tag"] == "c-aaaaaaa" and out["index_id"] == ""


def test_resolve_step_executed_rollout_mode(
    steps: dict[str, dict[str, Any]], tmp_path: Path
) -> None:
    rc, out = _run_resolve(steps, tmp_path, "20261116T020000Z")
    assert rc == 0 and out["mode"] == "rollout"
    assert out["tag"] == "ix-20261116t020000z"  # lower-case: Cloud Run tags must be
    assert out["index_id"] == "20261116T020000Z"


@pytest.mark.parametrize(
    "bad",
    [
        "../x",
        "20261116T020000z",
        "20261116",
        "20261116T020000Z; rm -rf /",
        "$(id)",
        "a b",
        "2026\n",
        "20261116T020000Z\nmode=code",  # valid first line + injected GITHUB_OUTPUT line
    ],
)
def test_resolve_step_executed_rejects_hostile_ids(
    steps: dict[str, dict[str, Any]], tmp_path: Path, bad: str
) -> None:
    rc, out = _run_resolve(steps, tmp_path, bad)
    assert rc != 0 and "mode" not in out


# --- catalogue-refresh.yml ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def refresh() -> dict[str, Any]:
    return _load(REFRESH)


def test_rollout_job_is_deploy_yml_called_with_the_build_id_and_least_privilege(
    refresh: dict[str, Any],
) -> None:
    job = refresh["jobs"]["rollout"]
    assert job["uses"] == "./.github/workflows/deploy.yml"
    assert job["with"] == {"index_build_id": "${{ needs.publish.outputs.build_id }}"}
    assert job["permissions"] == {
        "contents": "read",
        "actions": "read",
        "id-token": "write",
        "issues": "write",
    }
    assert set(job["needs"]) == {"publish", "preflight"}
    cond = " ".join(job["if"].split())
    # unreachable unless publish=true AND the publish job reported a published build AND preflight passed
    assert "inputs.publish == true" in cond
    assert "needs.publish.outputs.published == 'true'" in cond
    assert "needs.preflight.result == 'success'" in cond


def test_retention_only_after_a_successful_rollout_and_never_deletes(
    refresh: dict[str, Any],
) -> None:
    job = refresh["jobs"]["retain"]
    assert job["if"] == "${{ !cancelled() && needs.rollout.result == 'success' }}"
    runs = " ".join(s.get("run", "") for s in job["steps"])
    assert "expire_builds.py" in runs and "--apply" in runs and "--keep 3" in runs
    assert "delete" not in runs.replace("deletes", "")  # no delete verb anywhere in the job
    assert "rm " not in runs


def test_retain_job_re_check_wiring_and_shell_safety(refresh: dict[str, Any]) -> None:
    job = refresh["jobs"]["retain"]
    assert job["permissions"] == {"contents": "read", "id-token": "write"}  # minimal
    steps = job["steps"]
    # no expression, input or event payload is ever interpolated into a shell script
    for step in steps:
        run = step.get("run", "")
        assert "${{" not in run and "inputs." not in run and "github.event." not in run
    # the deployer token is requested on the deployer auth step, before the publisher auth step
    auths = [s for s in steps if "auth@" in s.get("uses", "")]
    assert [a["with"]["service_account"] for a in auths] == [
        "${{ env.DEPLOYER_SA }}",
        "${{ env.PUBLISHER_SA }}",
    ]
    assert auths[0]["with"]["token_format"] == "access_token" and "token_format" not in auths[1]["with"]
    # ... and reaches the marking step only through env: (masked), never as an argument
    mark = next(s for s in steps if "expire_builds.py" in s.get("run", ""))
    assert mark["env"] == {"RUN_ACCESS_TOKEN": f"${{{{ steps.{auths[0]['id']}.outputs.access_token }}}}"}
    assert "RUN_ACCESS_TOKEN" not in mark["run"] and "access_token" not in mark["run"]
    for flag in ('--project "$GCP_PROJECT"', '--region "$REGION"', '--service "$SERVICE"'):
        assert flag in mark["run"]
    assert steps.index(auths[1]) < steps.index(mark)  # storage writes use the publisher's ADC


def test_preflight_gates_the_rollout_on_the_previous_builds_existence(
    refresh: dict[str, Any],
) -> None:
    job = refresh["jobs"]["preflight"]
    runs = " ".join(s.get("run", "") for s in job["steps"])
    assert "rollout_checks.py preflight" in runs and "rev-prev.json" in runs
    assert "huggingface_hub" in runs  # the manifest comes from the Hugging Face copy
    # deployer first (Cloud Run read), publisher second (bucket listing)
    auths = [s["with"]["service_account"] for s in job["steps"] if "auth@" in s.get("uses", "")]
    assert auths == ["${{ env.DEPLOYER_SA }}", "${{ env.PUBLISHER_SA }}"]


def test_alert_covers_every_stage_and_only_alert_holds_issues_write(
    refresh: dict[str, Any],
) -> None:
    assert set(refresh["jobs"]["alert"]["needs"]) == {
        "seed", "build", "publish", "preflight", "rollout", "retain",
    }  # fmt: skip
    holders = [n for n, j in refresh["jobs"].items() if "issues" in (j.get("permissions") or {})]
    assert holders == ["rollout", "evidence-alert", "alert"]  # rollout only forwards it to deploy.yml's count job
    assert refresh["permissions"] == {}


# --- no revision deletion; read-only revision-count alert ---------------------------------

COUNT_JOB = "revision-count"


def test_no_workflow_deletes_a_revision_and_deploy_has_no_prune_input(
    deploy: dict[str, Any],
) -> None:
    assert "prune_revisions" not in deploy["on"]["workflow_dispatch"]["inputs"]
    for path in (DEPLOY, REFRESH):
        text = path.read_text(encoding="utf-8")
        assert "revisions delete" not in text and "prune_revisions" not in text


def test_revision_count_is_a_separate_read_only_job_after_deploy(deploy: dict[str, Any]) -> None:
    job = deploy["jobs"][COUNT_JOB]
    assert job["needs"] == "deploy" and "needs.deploy.result == 'success'" in job["if"]
    assert job["permissions"] == {"contents": "read", "id-token": "write", "issues": "write"}
    assert deploy["jobs"]["deploy"]["permissions"].get("issues") is None  # deploy job not widened
    runs = " ".join(s.get("run", "") for s in job["steps"])
    assert "gcloud run revisions list" in runs and "--format=json" in runs
    assert "revision_alert.py" in runs
    assert not any(w in runs for w in ("delete", "update", "deploy", "update-traffic"))


def test_revision_count_failure_is_not_reported_as_a_failed_rollout(deploy: dict[str, Any]) -> None:
    # fail-closed and visible on ordinary deploys; softened only for the called (rollout) run
    assert deploy["jobs"][COUNT_JOB]["continue-on-error"] == "${{ inputs.index_build_id != '' }}"


def test_rollout_caller_grants_issues_write_for_the_called_count_job(
    refresh: dict[str, Any],
) -> None:
    assert refresh["jobs"]["rollout"]["permissions"]["issues"] == "write"


def test_rollout_passes_only_the_deploy_and_reader_secrets_explicitly(
    deploy: dict[str, Any], refresh: dict[str, Any]
) -> None:
    # the two deployer secrets + the two read-only CI index-reader secrets (preflight job, MED-2)
    names = ("GCP_DEPLOY_WIF_PROVIDER", "GCP_DEPLOY_SERVICE_ACCOUNT", "WIF_PROVIDER", "WIF_SERVICE_ACCOUNT")
    assert refresh["jobs"]["rollout"]["secrets"] == {n: "${{ secrets.%s }}" % n for n in names}
    declared = deploy["on"]["workflow_call"]["secrets"]
    assert set(declared) == set(names) and all(v["required"] is False for v in declared.values())
    assert "inherit" not in REFRESH.read_text(encoding="utf-8")


# --- MED-2: refuse to roll out a build that retention already marked ------------------------

PRE = "index-preflight"


def test_index_preflight_job_runs_only_in_rollout_mode_with_minimal_permissions(
    deploy: dict[str, Any],
) -> None:
    job = deploy["jobs"][PRE]
    cond = " ".join(job["if"].split())
    assert "inputs.index_build_id != ''" in cond and "github.ref == 'refs/heads/master'" in cond
    assert job["permissions"] == {"contents": "read", "id-token": "write"}
    assert "needs" not in job  # nothing else can run before it; it gates `deploy` instead


def test_deploy_needs_the_preflight_and_a_skipped_preflight_only_passes_a_code_deploy(
    deploy: dict[str, Any],
) -> None:
    job = deploy["jobs"]["deploy"]
    assert job["needs"] == PRE
    cond = " ".join(job["if"].split())
    assert "needs.index-preflight.result == 'success'" in cond
    # skipped is acceptable ONLY when no build id was given (ordinary code deploy)
    assert "needs.index-preflight.result == 'skipped' && inputs.index_build_id == ''" in cond
    assert "failure" not in cond and "always()" not in cond


def test_preflight_uses_the_read_only_reader_never_the_deployer(deploy: dict[str, Any]) -> None:
    job = deploy["jobs"][PRE]
    auths = [s for s in job["steps"] if "auth@" in s.get("uses", "")]
    assert len(auths) == 1
    assert auths[0]["with"] == {
        "workload_identity_provider": "${{ secrets.WIF_PROVIDER }}",
        "service_account": "${{ secrets.WIF_SERVICE_ACCOUNT }}",
    }
    text = yaml.safe_dump(job)
    assert "GCP_DEPLOY" not in text and "gcloud" not in text
    for step in job["steps"]:
        run = step.get("run", "")
        assert "${{" not in run and "inputs." not in run and "github.event." not in run
    # and the deploy job never sees the reader's secrets
    assert "secrets.WIF_" not in yaml.safe_dump(deploy["jobs"]["deploy"])


def test_preflight_runs_the_checker_after_auth_with_values_through_env(
    deploy: dict[str, Any],
) -> None:
    steps = deploy["jobs"][PRE]["steps"]
    names = [s.get("name", "") for s in steps]
    check = next(s for s in steps if "check_build_usable.py" in s.get("run", ""))
    assert steps.index(check) > max(i for i, s in enumerate(steps) if "auth@" in s.get("uses", ""))
    assert '--build-id "$INDEX_ID"' in check["run"] and '--bucket "$BUCKET"' in check["run"]
    assert check["env"]["INDEX_ID"] == "${{ inputs.index_build_id }}"
    # the id format check stays, in the preflight and in the deploy job
    assert any("build id" in n.lower() for n in names)
    assert "[[ \"$INDEX_ID\" =~ ^[0-9]{8}T[0-9]{6}Z$ ]]" in "".join(s.get("run", "") for s in steps)
    # a missing reader secret fails the job (never a silent skip)
    gate = next(s for s in steps if "WIF_PROVIDER" in (s.get("env") or {}))
    assert "exit 1" in gate["run"] and "if" not in gate


def test_no_gcloud_run_command_or_deployer_auth_can_precede_the_preflight(
    deploy: dict[str, Any],
) -> None:
    # jobs: the only way to reach `deploy` is through its `needs`; nothing in the preflight job
    # touches Cloud Run, and the deployer secrets appear only in the deploy job.
    assert deploy["jobs"]["deploy"]["needs"] == PRE
    assert "GCP_DEPLOY" in yaml.safe_dump(deploy["jobs"]["deploy"])
    assert "run services" not in yaml.safe_dump(deploy["jobs"][PRE])


ATTEMPT = "Require the preflight from THIS run attempt (index rollout)"


def test_preflight_exposes_the_run_attempt_it_executed_in(deploy: dict[str, Any]) -> None:
    # MED-1: "Re-run failed jobs" reuses an old preflight `success`; the attempt number exposes it.
    job = deploy["jobs"][PRE]
    assert job["outputs"] == {"attempt": "${{ steps.attempt.outputs.attempt }}"}
    step = next(s for s in job["steps"] if s.get("id") == "attempt")
    assert step["env"] == {"RUN_ATTEMPT": "${{ github.run_attempt }}"}
    assert "${{" not in step["run"] and "attempt=$RUN_ATTEMPT" in step["run"]
    assert "GITHUB_OUTPUT" in step["run"]


def test_deploy_compares_the_attempt_first_in_rollout_mode_only(deploy: dict[str, Any]) -> None:
    first = deploy["jobs"]["deploy"]["steps"][0]
    assert first["name"] == ATTEMPT  # before the target resolution, any auth or any gcloud call
    assert first["if"] == "inputs.index_build_id != ''"  # code deploys: the step does nothing
    assert first["env"] == {
        "PREFLIGHT_ATTEMPT": "${{ needs.index-preflight.outputs.attempt }}",
        "RUN_ATTEMPT": "${{ github.run_attempt }}",
    }
    run = first["run"]
    assert "${{" not in run and "inputs." not in run and "github.event." not in run
    assert '[ -n "$PREFLIGHT_ATTEMPT" ]' in run and '"$PREFLIGHT_ATTEMPT" = "$RUN_ATTEMPT"' in run
    assert "::error::" in run and "Re-run all jobs" in run and "exit 1" in run


def _bash() -> str:
    """Git Bash on Windows (``bash`` on PATH may be the WSL stub), else ``bash`` from PATH."""
    found = shutil.which("bash")
    if os.name == "nt":
        git = shutil.which("git")
        roots = list(Path(git).resolve().parents)[:3] if git else []
        candidates = [r / "bin" / "bash.exe" for r in roots]
        stub = found is None or any(s in found.lower() for s in ("system32", "windowsapps"))
        fallback = None if stub else found
        found = next((str(c) for c in candidates if c.is_file()), fallback)
    if found is None:
        if os.environ.get("CI"):
            pytest.fail("bash not found in CI")
        pytest.skip("bash not available")
    return found


def _run_attempt_guard(
    deploy: dict[str, Any], preflight_attempt: str, run_attempt: str
) -> subprocess.CompletedProcess[str]:
    """Execute the guard step's own ``run`` block as a default Linux runner does (``bash -e``)."""
    step = next(s for s in deploy["jobs"]["deploy"]["steps"] if s.get("name") == ATTEMPT)
    values = {
        "${{ needs.index-preflight.outputs.attempt }}": preflight_attempt,
        "${{ github.run_attempt }}": run_attempt,
    }

    def substitute(text: str) -> str:
        for expression, value in values.items():
            text = text.replace(expression, value)
        assert "${{" not in text, f"unsubstituted expression in: {text}"
        return text

    env = {**os.environ, **{k: substitute(v) for k, v in step["env"].items()}}
    return subprocess.run(  # noqa: S603
        [_bash(), "--noprofile", "--norc", "-e", "-c", substitute(step["run"])],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("preflight_attempt", "run_attempt", "passes"),
    [("1", "1", True), ("1", "2", False), ("", "1", False), ("", "", False)],
)
def test_attempt_guard_executed(
    deploy: dict[str, Any], preflight_attempt: str, run_attempt: str, passes: bool
) -> None:
    done = _run_attempt_guard(deploy, preflight_attempt, run_attempt)
    assert (done.returncode == 0) is passes, done.stdout + done.stderr


def test_attempt_guard_failure_stops_the_job(deploy: dict[str, Any]) -> None:
    step = next(s for s in deploy["jobs"]["deploy"]["steps"] if s.get("name") == ATTEMPT)
    assert "continue-on-error" not in step


def test_attempt_guard_message_offers_a_rollout_of_the_published_build(
    deploy: dict[str, Any],
) -> None:
    message = _run_attempt_guard(deploy, "1", "2").stdout
    assert "Re-run all jobs" in message and "crawls the stores again" in message
    assert "dispatch deploy.yml with index_build_id" in message


def test_catalogue_refresh_rollout_job_passes_the_reader_secrets(refresh: dict[str, Any]) -> None:
    sec = refresh["jobs"]["rollout"]["secrets"]
    assert sec["WIF_PROVIDER"] == "${{ secrets.WIF_PROVIDER }}"
    assert sec["WIF_SERVICE_ACCOUNT"] == "${{ secrets.WIF_SERVICE_ACCOUNT }}"
