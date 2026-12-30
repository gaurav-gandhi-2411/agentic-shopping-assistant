"""A skipped ancestor job must not silently skip the rest of catalogue-refresh.yml.

GitHub applies an implicit ``success()`` to a job's ``if:`` unless the expression contains a status
function, and ``success()`` is false when ANY ancestor job was skipped. ``seed`` is skipped on
branches and whenever prev_run_id is set, so without ``!cancelled()``/``always()`` the publish,
preflight, rollout and retain jobs were skipped while the run still ended green (seen on the real
dry run 49912305830). Hermetic: parses the workflow and evaluates its ``if:`` expressions.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

WF = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "catalogue-refresh.yml"
REPO = "gaurav-gandhi-2411/agentic-shopping-assistant"
MASTER, BRANCH = "refs/heads/master", "refs/heads/chore/x"


@pytest.fixture(scope="module")
def jobs() -> dict[str, dict[str, Any]]:
    return yaml.safe_load(WF.read_text(encoding="utf-8"))["jobs"]


def _needs(job: dict[str, Any]) -> list[str]:
    n = job.get("needs") or []
    return [n] if isinstance(n, str) else list(n)


def _ancestors(jobs: dict[str, dict[str, Any]], name: str) -> set[str]:
    out: set[str] = set()
    for dep in _needs(jobs[name]):
        out |= {dep} | _ancestors(jobs, dep)
    return out


def _cond(job: dict[str, Any]) -> str:
    return " ".join(str(job.get("if", "")).split())


def test_every_job_downstream_of_a_skippable_job_has_an_explicit_status_function(
    jobs: dict[str, dict[str, Any]],
) -> None:
    skippable = {n for n, j in jobs.items() if "if" in j}
    assert "seed" in skippable
    bad = []
    for name, job in jobs.items():
        if _ancestors(jobs, name) & skippable:
            cond = _cond(job).removeprefix("${{").strip()
            if not cond.startswith(("!cancelled()", "always()")):
                bad.append(name)
    assert bad == [], f"implicit success() would skip these when an ancestor is skipped: {bad}"


def _evaluate(cond: str, ctx: dict[str, Any]) -> bool:
    """Evaluate the small expression subset these conditions use (status functions modelled)."""
    expr = cond.removeprefix("${{").removesuffix("}}").strip()
    expr = expr.replace("!cancelled()", "(not ctx_cancelled)").replace("always()", "True")
    expr = re.sub(r"!(?!=)", " not ", expr).replace("&&", " and ").replace("||", " or ")

    def path(m: re.Match[str]) -> str:
        return f"ctx[{m.group(0)!r}]"

    # Rewrite only outside quoted literals ('true' the string must stay 'true').
    parts = re.split(r"('[^']*')", expr)
    for i in range(0, len(parts), 2):
        p = re.sub(r"\btrue\b", "True", parts[i])
        p = re.sub(r"\bfalse\b", "False", p)
        parts[i] = re.sub(r"\b(?:needs|inputs|github)\.[A-Za-z_.\-]+", path, p)
    expr = "".join(parts)
    return bool(eval(expr, {"__builtins__": {}}, {"ctx": ctx, "ctx_cancelled": ctx["cancelled"]}))  # noqa: S307


def _ctx(
    *,
    seed: str = "skipped",
    build: str = "success",
    publish: str = "success",
    preflight: str = "success",
    rollout: str = "success",
    do_publish: bool = True,
    ref: str = MASTER,
    prev_run: str = "49912305830",
    published: str = "true",
    cancelled: bool = False,
    evidence_only: bool = False,
) -> dict[str, Any]:
    return {
        "cancelled": cancelled,
        "github.repository": REPO,
        "github.ref": ref,
        "inputs.publish": do_publish,
        "inputs.evidence_only": evidence_only,
        "inputs.prev_run_id": prev_run,
        "needs.seed.result": seed,
        "needs.build.result": build,
        "needs.publish.result": publish,
        "needs.publish.outputs.published": published,
        "needs.publish.outputs.build_id": "20261217T020000Z" if published == "true" else "",
        "needs.preflight.result": preflight,
        "needs.rollout.result": rollout,
    }


def _runs(jobs: dict[str, dict[str, Any]], job: str, ctx: dict[str, Any]) -> bool:
    cond = _cond(jobs[job])
    if not re.search(r"\b(?:always|cancelled|success|failure)\(\)", cond):
        # GitHub's implicit success(): every ancestor must have succeeded, "skipped" included
        if any(ctx.get(f"needs.{a}.result", "success") != "success" for a in _ancestors(jobs, job)):
            return False
    return _evaluate(cond, ctx)


def test_seed_skipped_build_ok_still_runs_publish_on_a_branch_dry_run(
    jobs: dict[str, dict[str, Any]],
) -> None:
    dry = _ctx(
        ref=BRANCH, do_publish=False, prev_run="", published="false",
        preflight="skipped", rollout="skipped",
    )  # fmt: skip
    assert _runs(jobs, "build", dry)
    assert _runs(jobs, "publish", dry)  # the real dry run skipped it here
    assert not _runs(jobs, "preflight", dry) and not _runs(jobs, "rollout", dry)
    assert not _runs(jobs, "retain", dry)


def test_an_evidence_only_run_stops_after_the_build_job(jobs: dict[str, dict[str, Any]]) -> None:
    ctx = _ctx(seed="success", do_publish=False, prev_run="", evidence_only=True,
               publish="skipped", preflight="skipped", rollout="skipped", published="")  # fmt: skip
    assert _runs(jobs, "build", ctx)
    assert not any(_runs(jobs, j, ctx) for j in ("publish", "preflight", "rollout", "retain"))


def test_seed_skipped_by_prev_run_id_reaches_preflight_rollout_and_retain_on_master(
    jobs: dict[str, dict[str, Any]],
) -> None:
    ctx = _ctx()  # seed skipped (prev_run_id set), publish=true, every gate passed
    assert _runs(jobs, "publish", ctx)
    assert _runs(jobs, "preflight", ctx)
    assert _runs(jobs, "rollout", ctx)
    assert _runs(jobs, "retain", ctx)


@pytest.mark.parametrize(
    ("job", "over"),
    [
        ("build", {"seed": "failure"}),
        ("publish", {"build": "failure"}),
        ("publish", {"build": "skipped"}),
        ("publish", {"cancelled": True}),
        ("preflight", {"publish": "failure"}),
        ("preflight", {"published": "false"}),
        ("preflight", {"ref": BRANCH}),
        ("preflight", {"do_publish": False}),
        ("rollout", {"preflight": "failure"}),
        ("rollout", {"preflight": "skipped"}),
        ("rollout", {"published": "false"}),
        ("rollout", {"do_publish": False}),
        ("retain", {"rollout": "failure"}),
        ("retain", {"rollout": "skipped"}),
    ],
)
def test_the_explicit_gates_still_block_when_a_real_gate_fails(
    jobs: dict[str, dict[str, Any]], job: str, over: dict[str, Any]
) -> None:
    assert not _runs(jobs, job, _ctx(**over))


def test_a_green_run_is_impossible_when_publish_did_not_run_after_a_good_build(
    jobs: dict[str, dict[str, Any]],
) -> None:
    run = " ".join(
        s.get("run", "") for s in jobs["alert"]["steps"] if s.get("name") == "Update prod-alert issues"
    )
    assert 'R_BUILD" = "success"' in run and "publish_did_not_run" in run
    assert "exit 1" in run
    assert _runs(jobs, "alert", _ctx(publish="skipped"))  # alert still runs to say so
