"""Unit tests for scripts/ops/api_docs_switch.py and its wiring (hermetic: tmp_path, no network)."""

from __future__ import annotations

import importlib.util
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
    assert 'ENV_VARS="DISABLE_API_DOCS=true"' in run
    assert run.count("--update-env-vars") == 1  # a repeated flag keeps only the last


def test_parity_step_uses_script(steps: list[dict]) -> None:
    run = _step(steps, "Assert new revision kept prod config")["run"]
    assert "check_parity.py rev-prev.json rev-new.json" in run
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
    assert {"name": "DISABLE_API_DOCS", "value": "true"} in env
