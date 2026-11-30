"""Unit tests for scripts/ops/api_docs_switch.py and its wiring (hermetic: tmp_path, no network)."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
from pathlib import Path

import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[1]
# Env overrides let a mutation check point these tests at a mutated copy.
_PATH = Path(
    os.environ.get("API_DOCS_SWITCH_PATH") or _ROOT / "scripts" / "ops" / "api_docs_switch.py"
)
_WORKFLOW = Path(os.environ.get("DEPLOY_YML_PATH") or _ROOT / ".github/workflows/deploy.yml")
_spec = importlib.util.spec_from_file_location("api_docs_switch", _PATH)
assert _spec is not None and _spec.loader is not None
ads = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ads)

FLAG_ENV = {"name": "DISABLE_API_DOCS", "value": "true"}


def _rev(env: list[dict], **over: object) -> dict:
    rev = {
        "metadata": {"annotations": {"autoscaling.knative.dev/maxScale": "1"}},
        "spec": {
            "containerConcurrency": 4,
            "timeoutSeconds": 300,
            "serviceAccountName": "sa@example.iam",
            "containers": [{"env": env, "resources": {"limits": {"cpu": "1", "memory": "4Gi"}}}],
        },
    }
    rev.update(over)
    return rev


BASE_ENV = [
    {"name": "DEMO_MODE", "value": "true"},
    {"name": "GROQ_API_KEY", "valueFrom": {"secretKeyRef": {"name": "k", "key": "latest"}}},
]


def test_only_flag_differs_ok() -> None:
    ads.check_parity(_rev(BASE_ENV), _rev([*BASE_ENV, FLAG_ENV]))


def test_flag_present_on_both_ok() -> None:
    ads.check_parity(_rev([*BASE_ENV, FLAG_ENV]), _rev([FLAG_ENV, *BASE_ENV]))


def test_extra_other_env_fails() -> None:
    new = _rev([*BASE_ENV, FLAG_ENV, {"name": "OTHER", "value": "1"}])
    with pytest.raises(ads.GateFailure, match="differs"):
        ads.check_parity(_rev(BASE_ENV), new)


def test_changed_other_env_value_fails() -> None:
    changed = [{"name": "DEMO_MODE", "value": "false"}, BASE_ENV[1]]
    with pytest.raises(ads.GateFailure, match="differs"):
        ads.check_parity(_rev(BASE_ENV), _rev([*changed, FLAG_ENV]))


def test_removed_other_env_fails() -> None:
    with pytest.raises(ads.GateFailure, match="differs"):
        ads.check_parity(_rev(BASE_ENV), _rev([BASE_ENV[0], FLAG_ENV]))


def test_non_env_difference_fails() -> None:
    new = _rev([*BASE_ENV, FLAG_ENV])
    new["spec"]["containers"][0]["resources"]["limits"]["memory"] = "2Gi"
    with pytest.raises(ads.GateFailure, match="limits"):
        ads.check_parity(_rev(BASE_ENV), new)


def _mut_max_scale(r: dict) -> None:
    r["metadata"]["annotations"]["autoscaling.knative.dev/maxScale"] = "2"


def _mut_concurrency(r: dict) -> None:
    r["spec"]["containerConcurrency"] = 80


def _mut_timeout(r: dict) -> None:
    r["spec"]["timeoutSeconds"] = 900


def _mut_sa(r: dict) -> None:
    r["spec"]["serviceAccountName"] = "other@example.iam"


@pytest.mark.parametrize(
    ("mutate", "field"),
    [
        (_mut_max_scale, "maxScale"),
        (_mut_concurrency, "concurrency"),
        (_mut_timeout, "timeout"),
        (_mut_sa, "serviceAccount"),
    ],
)
def test_single_non_env_field_difference_fails(mutate, field: str) -> None:
    new = _rev([*BASE_ENV, FLAG_ENV])
    mutate(new)
    with pytest.raises(ads.GateFailure, match=field):
        ads.check_parity(_rev(BASE_ENV), new)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [{"name": "DISABLE_API_DOCS", "value": "false"}],
        [{"name": "DISABLE_API_DOCS", "value": ""}],
        [{"name": "DISABLE_API_DOCS", "valueFrom": {"secretKeyRef": {"name": "s", "key": "1"}}}],
        [FLAG_ENV, FLAG_ENV],
        [{"name": "DISABLE_API_DOCS", "value": "TRUE"}],  # literal lowercase "true" only
    ],
)
def test_flag_missing_or_not_literal_true_fails(bad: list[dict]) -> None:
    with pytest.raises(ads.GateFailure, match="DISABLE_API_DOCS=true"):
        ads.check_parity(_rev(BASE_ENV), _rev([*BASE_ENV, *bad]))


def test_malformed_revision_fails_closed() -> None:
    with pytest.raises(ads.GateFailure):
        ads.check_parity({}, _rev([*BASE_ENV, FLAG_ENV]))


def test_cli_parity_exit_codes(tmp_path: Path) -> None:
    prev, ok, bad = (tmp_path / n for n in ("prev.json", "ok.json", "bad.json"))
    prev.write_text(json.dumps(_rev(BASE_ENV)))
    ok.write_text(json.dumps(_rev([*BASE_ENV, FLAG_ENV])))
    bad.write_text(json.dumps(_rev(BASE_ENV)))
    assert ads.main(["parity", str(prev), str(ok)]) == 0
    assert ads.main(["parity", str(prev), str(bad)]) == 1
    assert ads.main(["parity", str(prev), str(tmp_path / "missing.json")]) == 1


def _fetch(overrides: dict[str, int]):
    table = {"/openapi.json": 404, "/docs": 404, "/redoc": 404, "/ping": 200, "/readyz": 200}
    table.update(overrides)
    return lambda url: table[url.removeprefix("https://t.example")]


def test_routes_ok() -> None:
    ads.check_routes("https://t.example/", _fetch({}))


@pytest.mark.parametrize(
    "over",
    [{"/openapi.json": 200}, {"/docs": 200}, {"/redoc": 307}, {"/ping": 404}, {"/readyz": 0}],
)
def test_routes_wrong_status_fails(over: dict[str, int]) -> None:
    with pytest.raises(ads.GateFailure):
        ads.check_routes("https://t.example", _fetch(over))


def test_fetch_status_closed_port_is_0_and_routes_fail() -> None:
    import socket

    with socket.socket() as s:  # bind then close: a localhost port nothing listens on
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    assert ads.fetch_status(base + "/ping") == 0
    with pytest.raises(ads.GateFailure):
        ads.check_routes(base)


def test_routes_unreachable_fails_closed() -> None:
    with pytest.raises(ads.GateFailure):
        ads.check_routes("https://t.example", lambda _u: 0)


# --- wiring ---------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def steps() -> list[dict]:
    (job,) = yaml.safe_load(_WORKFLOW.read_text(encoding="utf-8"))["jobs"].values()
    return job["steps"]


def _step(steps: list[dict], name: str) -> dict:
    return next(s for s in steps if s.get("name") == name)


def _idx(steps: list[dict], name: str) -> int:
    return [s.get("name") for s in steps].index(name)


def test_deploy_sets_flag(steps: list[dict]) -> None:
    run = _step(steps, "Deploy no-traffic tagged revision")["run"]
    assert "--update-env-vars DISABLE_API_DOCS=true" in run


def test_parity_step_uses_script(steps: list[dict]) -> None:
    run = _step(steps, "Assert new revision kept prod config")["run"]
    assert "api_docs_switch.py parity rev-prev.json rev-new.json" in run
    assert "diff -u" not in run  # no second, unfiltered env diff left behind


def test_routes_check_between_smoke_and_shift(steps: list[dict]) -> None:
    name = "Assert API docs hidden on tag URL"
    run = _step(steps, name)["run"]
    assert "api_docs_switch.py routes" in run
    assert _idx(steps, "Smoke test tag URL (liveness, /readyz, 1 /chat = 2 measured LLM calls)") < (
        _idx(steps, name)
    )
    assert _idx(steps, name) < _idx(steps, "Shift 100% traffic to new revision")


def test_service_yaml_carries_flag() -> None:
    svc = yaml.safe_load((_ROOT / "deploy" / "service.yaml").read_text(encoding="utf-8"))
    env = svc["spec"]["template"]["spec"]["containers"][0]["env"]
    assert copy.deepcopy(FLAG_ENV) in env
