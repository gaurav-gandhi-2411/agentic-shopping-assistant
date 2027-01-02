"""The billing kill-switch (deploy/billing-killswitch/main.py, docs/ops/billing-killswitch.md).

Hermetic: no network, no Google. The Cloud Billing API is a fake.
"""

from __future__ import annotations

import base64
import importlib.util
import json
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "deploy" / "billing-killswitch" / "main.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("billing_killswitch_main", SRC)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


ks = _load()

PROJECT = "stylemaitri-prod-260813"
ACCOUNT = "AAAAAA-BBBBBB-CCCCCC"
BUDGET = "budget-123"
NOW = datetime(2027, 2, 14, 10, 0, tzinfo=UTC)
ENV = {
    "PROJECT_ID": PROJECT,
    "LIMIT": "5",
    "CURRENCY": "USD",
    "BILLING_ACCOUNT_ID": ACCOUNT,
    "BUDGET_ID": BUDGET,
    "DRY_RUN": "false",
}


def _cfg(**over: str) -> Any:
    return ks.load_config({**ENV, **over})


def _attrs(**over: str) -> dict[str, str]:
    return {"billingAccountId": ACCOUNT, "budgetId": BUDGET, "schemaVersion": "1.0", **over}


def _data(**over: Any) -> bytes:
    body = {
        "budgetDisplayName": "stylemaitri-5usd",
        "costAmount": 5.01,
        "costIntervalStart": "2027-02-01T08:00:00Z",
        "budgetAmount": 5.0,
        "budgetAmountType": "SPECIFIED_AMOUNT",
        "currencyCode": "USD",
        **over,
    }
    body = {k: v for k, v in body.items() if v is not None}
    return json.dumps(body).encode()


@dataclass
class FakeBilling:
    enabled: bool = True
    detach_works: bool = True
    calls: list[str] = field(default_factory=list)

    def billing_enabled(self, project_id: str) -> bool:
        self.calls.append(f"get:{project_id}")
        return self.enabled

    def detach(self, project_id: str) -> None:
        self.calls.append(f"detach:{project_id}")
        if self.detach_works:
            self.enabled = False


# --- configuration: fail closed, dry run by default ------------------------------------------------


def test_dry_run_is_the_default() -> None:
    env = {k: v for k, v in ENV.items() if k != "DRY_RUN"}
    assert ks.load_config(env).dry_run is True


@pytest.mark.parametrize("value", ["", "0", "no", "False ", "off", "yes", "true", "TRUE"])
def test_only_the_exact_word_false_switches_dry_run_off(value: str) -> None:
    assert _cfg(DRY_RUN=value).dry_run is True


def test_false_switches_dry_run_off() -> None:
    assert _cfg(DRY_RUN="false").dry_run is False


@pytest.mark.parametrize("name", ["PROJECT_ID", "LIMIT", "CURRENCY", "BILLING_ACCOUNT_ID", "BUDGET_ID"])
def test_a_missing_setting_is_refused(name: str) -> None:
    env = {k: v for k, v in ENV.items() if k != name}
    with pytest.raises(ks.ConfigError, match=name):
        ks.load_config(env)


@pytest.mark.parametrize("limit", ["abc", "0", "-1", "NaN", "Infinity", ""])
def test_a_limit_that_is_not_a_positive_number_is_refused(limit: str) -> None:
    with pytest.raises(ks.ConfigError, match="LIMIT"):
        _cfg(LIMIT=limit)


def test_the_limit_is_a_decimal() -> None:
    assert _cfg(LIMIT="4.99").limit == Decimal("4.99")


# --- the decision ---------------------------------------------------------------------------------


def test_cost_at_or_above_the_limit_detaches() -> None:
    assert ks.decide(_cfg(), _attrs(), _data(costAmount=5.0), NOW).action == "detach"
    assert ks.decide(_cfg(), _attrs(), _data(costAmount=12.34), NOW).action == "detach"


def test_cost_below_the_limit_is_ignored() -> None:
    verdict = ks.decide(_cfg(), _attrs(), _data(costAmount=4.99), NOW)
    assert verdict.action == "ignore"


def test_forecast_alone_never_detaches() -> None:
    data = _data(costAmount=0.5, forecastThresholdExceeded=1.0, alertThresholdExceeded=None)
    assert ks.decide(_cfg(), _attrs(), data, NOW).action == "ignore"


def test_the_limit_of_the_function_wins_over_the_budget_amount_in_the_message() -> None:
    """Someone who edits the budget to $1000 must not switch the kill-switch off; a $1 budget must not lower it."""
    assert ks.decide(_cfg(), _attrs(), _data(costAmount=6.0, budgetAmount=1000.0), NOW).action == "detach"
    assert ks.decide(_cfg(), _attrs(), _data(costAmount=2.0, budgetAmount=1.0), NOW).action == "ignore"


@pytest.mark.parametrize(
    ("attrs", "word"),
    [
        ({"billingAccountId": "OTHER"}, "billing account"),
        ({"budgetId": "other-budget"}, "budget"),
    ],
)
def test_a_message_of_another_account_or_budget_is_refused(attrs: dict[str, str], word: str) -> None:
    verdict = ks.decide(_cfg(), _attrs(**attrs), _data(costAmount=99.0), NOW)
    assert verdict.action == "refuse" and word in verdict.reason


def test_missing_attributes_are_refused() -> None:
    assert ks.decide(_cfg(), {}, _data(costAmount=99.0), NOW).action == "refuse"


def test_another_currency_is_refused() -> None:
    """A budget in INR and a limit in USD would compare rupees with dollars."""
    verdict = ks.decide(_cfg(), _attrs(), _data(costAmount=500.0, currencyCode="INR"), NOW)
    assert verdict.action == "refuse" and "currency" in verdict.reason


@pytest.mark.parametrize(
    "data",
    [
        b"not json",
        b"[]",
        json.dumps({"currencyCode": "USD", "costIntervalStart": "2027-02-01T00:00:00Z"}).encode(),
        json.dumps({"costAmount": "five", "currencyCode": "USD", "costIntervalStart": "2027-02-01T00:00:00Z"}).encode(),
        json.dumps({"costAmount": True, "currencyCode": "USD", "costIntervalStart": "2027-02-01T00:00:00Z"}).encode(),
        json.dumps({"costAmount": 9.0, "currencyCode": "USD"}).encode(),
        json.dumps({"costAmount": 9.0, "currencyCode": "USD", "costIntervalStart": "yesterday"}).encode(),
    ],
)
def test_an_unreadable_message_is_refused_not_acted_on(data: bytes) -> None:
    assert ks.decide(_cfg(), _attrs(), data, NOW).action == "refuse"


@pytest.mark.parametrize("raw", ['"costAmount": Infinity', '"costAmount": 1e999', '"costAmount": NaN', '"costAmount": -Infinity'])
def test_a_cost_that_is_not_a_finite_number_is_refused(raw: str) -> None:
    """json.loads accepts NaN and Infinity; Decimal(inf) >= 5 would detach, NaN would raise."""
    data = ('{' + raw + ', "currencyCode": "USD", "costIntervalStart": "2027-02-01T08:00:00Z"}').encode()
    assert ks.decide(_cfg(), _attrs(), data, NOW).action == "refuse"


def test_a_negative_cost_is_refused() -> None:
    assert ks.decide(_cfg(), _attrs(), _data(costAmount=-1.0), NOW).action == "refuse"


@pytest.mark.parametrize("start", ["0001-01-01T00:00:00+00:00", "2027-02-01T08:00:00"])
def test_an_extreme_or_naive_period_start_is_refused_not_raised(start: str) -> None:
    assert ks.decide(_cfg(), _attrs(), _data(costAmount=9.0, costIntervalStart=start), NOW).action == "refuse"


def test_a_far_future_period_start_is_ignored_not_raised() -> None:
    data = _data(costAmount=9.0, costIntervalStart="9999-12-31T23:59:59+00:00")
    assert ks.decide(_cfg(), _attrs(), data, NOW).action == "ignore"


def test_the_summer_month_boundary_in_pacific_time() -> None:
    """In summer budget months start at 07:00 UTC (PDT)."""
    data = _data(costAmount=7.0, costIntervalStart="2027-07-01T07:00:00Z")
    assert ks.decide(_cfg(), _attrs(), data, datetime(2027, 8, 1, 6, 0, tzinfo=UTC)).action == "detach"
    assert ks.decide(_cfg(), _attrs(), data, datetime(2027, 8, 1, 8, 0, tzinfo=UTC)).action == "ignore"


def test_a_late_message_of_an_earlier_month_is_ignored() -> None:
    """Early in March a delayed February message must not detach a project that starts the month at $0."""
    data = _data(costAmount=7.0, costIntervalStart="2027-01-01T08:00:00Z")
    verdict = ks.decide(_cfg(), _attrs(), data, NOW)
    assert verdict.action == "ignore" and "period" in verdict.reason


def test_the_period_is_compared_in_pacific_time_as_billing_does() -> None:
    """Budget months start at midnight US/Pacific (08:00 UTC in winter). 07:00 UTC on 1 March is still February there."""
    data = _data(costAmount=7.0, costIntervalStart="2027-02-01T08:00:00Z")
    assert ks.decide(_cfg(), _attrs(), data, datetime(2027, 3, 1, 7, 0, tzinfo=UTC)).action == "detach"
    assert ks.decide(_cfg(), _attrs(), data, datetime(2027, 3, 1, 9, 0, tzinfo=UTC)).action == "ignore"


# --- acting on it ---------------------------------------------------------------------------------


def test_dry_run_never_calls_detach() -> None:
    api = FakeBilling()
    out = ks.handle(_cfg(DRY_RUN="true"), _attrs(), _data(costAmount=50.0), api, NOW)
    assert out == "would-detach" and not any(c.startswith("detach") for c in api.calls)


def test_a_real_run_detaches_once_and_confirms() -> None:
    api = FakeBilling()
    assert ks.handle(_cfg(), _attrs(), _data(costAmount=5.5), api, NOW) == "detached"
    assert api.calls == [f"get:{PROJECT}", f"detach:{PROJECT}", f"get:{PROJECT}"]


def test_an_already_detached_project_is_left_alone() -> None:
    api = FakeBilling(enabled=False)
    assert ks.handle(_cfg(), _attrs(), _data(costAmount=5.5), api, NOW) == "already-detached"
    assert api.calls == [f"get:{PROJECT}"]


def test_a_detach_that_did_not_take_effect_raises() -> None:
    api = FakeBilling(detach_works=False)
    with pytest.raises(ks.DetachError):
        ks.handle(_cfg(), _attrs(), _data(costAmount=5.5), api, NOW)


@pytest.mark.parametrize("cost", [0.0, 4.99])
def test_below_the_limit_google_is_not_even_asked(cost: float) -> None:
    api = FakeBilling()
    assert ks.handle(_cfg(), _attrs(), _data(costAmount=cost), api, NOW) == "ignored"
    assert api.calls == []


def test_a_refused_message_asks_google_nothing() -> None:
    api = FakeBilling()
    assert ks.handle(_cfg(), _attrs(budgetId="x"), _data(costAmount=50.0), api, NOW) == "refused"
    assert api.calls == []


def test_it_only_ever_touches_its_own_project() -> None:
    api = FakeBilling()
    ks.handle(_cfg(), _attrs(), _data(costAmount=50.0), api, NOW)
    assert {c.split(":", 1)[1] for c in api.calls} == {PROJECT}


# --- the entry point ------------------------------------------------------------------------------


def _event(data: bytes, attrs: dict[str, str]) -> SimpleNamespace:
    return SimpleNamespace(data={"message": {"data": base64.b64encode(data).decode(), "attributes": attrs}})


def test_the_entry_point_reads_a_pubsub_cloud_event(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    api = FakeBilling()
    for k, v in {**ENV, "DRY_RUN": "true"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(ks, "_api", lambda: api)
    monkeypatch.setattr(ks, "_now", lambda: NOW)
    ks.on_budget(_event(_data(costAmount=8.0), _attrs()))
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["outcome"] == "would-detach" and line["severity"] == "WARNING" and line["dry_run"] is True


def test_the_entry_point_survives_a_broken_event(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A broken message is logged as an error and not raised: a raise would only make Pub/Sub deliver it again."""
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(ks, "_api", lambda: FakeBilling())
    ks.on_budget(SimpleNamespace(data={"message": {"data": "%%%"}}))
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["outcome"] == "refused" and line["severity"] == "ERROR"


@pytest.mark.parametrize(
    "data",
    [None, "x", {"message": "x"}, {"message": {"data": 5}}, {"message": {"data": "", "attributes": "x"}}],
)
def test_the_entry_point_never_crashes_before_logging(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], data: Any
) -> None:
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(ks, "_api", lambda: FakeBilling())
    ks.on_budget(SimpleNamespace(data=data))
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["outcome"] == "refused" and line["severity"] == "ERROR"


def test_a_nan_cost_through_the_entry_point_logs_instead_of_raising(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(ks, "_api", lambda: FakeBilling())
    monkeypatch.setattr(ks, "_now", lambda: NOW)
    raw = b'{"costAmount": NaN, "currencyCode": "USD", "costIntervalStart": "2027-02-01T08:00:00Z"}'
    ks.on_budget(_event(raw, _attrs()))
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["outcome"] == "refused"


def test_the_entry_point_logs_no_message_text_beyond_the_numbers(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(ks, "_api", lambda: FakeBilling())
    monkeypatch.setattr(ks, "_now", lambda: NOW)
    ks.on_budget(_event(_data(costAmount=1.0, budgetDisplayName="secret-looking-name"), _attrs()))
    assert "secret-looking-name" not in capsys.readouterr().out


def test_a_refused_message_shows_its_budget_id_for_the_setup(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    for k, v in {**ENV, "BUDGET_ID": "not-known-yet"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(ks, "_api", lambda: FakeBilling())
    monkeypatch.setattr(ks, "_now", lambda: NOW)
    ks.on_budget(_event(_data(costAmount=1.0), _attrs()))
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["outcome"] == "refused" and line["budget_id"] == BUDGET


def test_the_http_client_calls_the_documented_endpoints() -> None:
    seen: list[tuple[str, str, Any]] = []

    class Session:
        def request(self, method: str, url: str, json: Any = None, timeout: float = 0) -> Any:
            seen.append((method, url, json))
            assert timeout > 0
            body = {"billingEnabled": method == "GET" and len(seen) == 1}
            return SimpleNamespace(status_code=200, json=lambda: body, raise_for_status=lambda: None)

    api = ks.CloudBilling(Session())
    assert api.billing_enabled(PROJECT) is True
    api.detach(PROJECT)
    base = f"https://cloudbilling.googleapis.com/v1/projects/{PROJECT}/billingInfo"
    assert seen == [("GET", base, None), ("PUT", base, {"billingAccountName": ""})]


def test_requirements_are_pinned() -> None:
    lines = [ln.strip() for ln in (SRC.parent / "requirements.txt").read_text(encoding="utf-8").splitlines()]
    pkgs = [ln for ln in lines if ln and not ln.startswith("#")]
    assert pkgs and all("==" in p for p in pkgs)
