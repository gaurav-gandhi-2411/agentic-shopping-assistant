"""Billing kill-switch: detach ONE project from its billing account once its actual monthly cost reaches a limit.

A Cloud Billing budget sends its state to a Pub/Sub topic several times a day; this Cloud Run function (2nd gen)
reads each message and, when the ACTUAL cost of the current budget month is at or above ``LIMIT``, removes the
billing account from ``PROJECT_ID``. Every paid service of the project then stops (the site goes down) until GG
links a billing account again. Setup, cost, test and restore: docs/ops/billing-killswitch.md.

Settings (environment, all required except DRY_RUN; a missing or odd value refuses every message):
    PROJECT_ID          the one project it may detach
    LIMIT               in the budget's currency, e.g. 5
    CURRENCY            the billing account's currency, e.g. USD; a message in another currency is refused
    BILLING_ACCOUNT_ID  only messages of this account count
    BUDGET_ID           only messages of this budget count
    DRY_RUN             anything except the exact word "false" means dry run: it logs what it would do

Design choices, each tested in tests/test_billing_killswitch.py:
    * the limit of the function counts, never the budget amount in the message (editing the budget cannot switch
      the kill-switch off);
    * forecasts never act, only costAmount;
    * a message of an earlier budget month is ignored (budget months run in US Pacific time, as billing does);
    * an unreadable or foreign message is logged as ERROR and never raised: a raise would only redeliver it;
    * a failed or unconfirmed detach IS raised, so it shows as a failed invocation;
    * logs carry numbers and outcomes only (structured JSON on stdout, read by Cloud Logging).
"""

from __future__ import annotations

import base64
import binascii
import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Literal, Protocol, TypeVar
from zoneinfo import ZoneInfo

F = TypeVar("F", bound=Callable[..., Any])

try:  # in Cloud Run the framework registers the CloudEvent signature; tests run without it
    import functions_framework

    _cloud_event: Callable[[F], F] = functions_framework.cloud_event
except ImportError:  # pragma: no cover - exercised only where the framework is absent

    def _cloud_event(f: F) -> F:
        return f


API = "https://cloudbilling.googleapis.com/v1"
SCOPE = "https://www.googleapis.com/auth/cloud-billing"
TIMEOUT_S = 30.0
BILLING_TZ = ZoneInfo("America/Los_Angeles")  # Cloud Billing months start at midnight Pacific time


class ConfigError(ValueError):
    """A setting is missing or not usable; the function acts on nothing."""


class DetachError(RuntimeError):
    """Google did not confirm that billing is off after the detach call."""


@dataclass(frozen=True)
class Config:
    project_id: str
    limit: Decimal
    currency: str
    billing_account_id: str
    budget_id: str
    dry_run: bool


@dataclass(frozen=True)
class Verdict:
    action: Literal["detach", "ignore", "refuse"]
    reason: str
    cost: Decimal | None = None


class BillingApi(Protocol):
    def billing_enabled(self, project_id: str) -> bool: ...

    def detach(self, project_id: str) -> None: ...


def load_config(env: Mapping[str, str]) -> Config:
    values = {}
    for name in ("PROJECT_ID", "LIMIT", "CURRENCY", "BILLING_ACCOUNT_ID", "BUDGET_ID"):
        if not (value := env.get(name, "").strip()):
            raise ConfigError(f"{name} is not set")
        values[name] = value
    try:
        limit = Decimal(values["LIMIT"])
    except InvalidOperation:
        raise ConfigError("LIMIT is not a number") from None
    if not limit.is_finite() or limit <= 0:
        raise ConfigError("LIMIT must be a positive number")
    return Config(
        project_id=values["PROJECT_ID"],
        limit=limit,
        currency=values["CURRENCY"].upper(),
        billing_account_id=values["BILLING_ACCOUNT_ID"],
        budget_id=values["BUDGET_ID"],
        dry_run=env.get("DRY_RUN", "true") != "false",
    )


def _billing_month(moment: datetime) -> tuple[int, int]:
    local = moment.astimezone(BILLING_TZ)
    return local.year, local.month


def decide(cfg: Config, attributes: Mapping[str, str], data: bytes, now: datetime) -> Verdict:
    """What one budget message asks for. Pure: no I/O."""
    if attributes.get("billingAccountId") != cfg.billing_account_id:
        return Verdict("refuse", "message of another billing account, or without one")
    if attributes.get("budgetId") != cfg.budget_id:
        return Verdict("refuse", "message of another budget, or without one")
    try:
        body = json.loads(data)
    except (ValueError, UnicodeDecodeError):
        return Verdict("refuse", "message data is not JSON")
    if not isinstance(body, dict):
        return Verdict("refuse", "message data is not an object")
    raw = body.get("costAmount")
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        return Verdict("refuse", "costAmount missing or not a number")
    cost = Decimal(str(raw))
    if not cost.is_finite() or cost < 0:  # json.loads accepts NaN and Infinity
        return Verdict("refuse", "costAmount is not a finite, non-negative number")
    if str(body.get("currencyCode", "")).upper() != cfg.currency:
        return Verdict("refuse", f"currency is not {cfg.currency}", cost)
    try:
        start = datetime.fromisoformat(str(body["costIntervalStart"]).replace("Z", "+00:00"))
    except (KeyError, ValueError):
        return Verdict("refuse", "costIntervalStart missing or unreadable", cost)
    if start.tzinfo is None:
        return Verdict("refuse", "costIntervalStart has no time zone", cost)
    try:
        same_month = _billing_month(start) == _billing_month(now)
    except (OverflowError, ValueError):  # e.g. year 1 or 9999 cannot be moved to Pacific time
        return Verdict("refuse", "costIntervalStart out of range", cost)
    if not same_month:
        return Verdict("ignore", "message of an earlier budget period", cost)
    if cost < cfg.limit:
        return Verdict("ignore", "actual cost below the limit", cost)
    return Verdict("detach", "actual cost at or above the limit", cost)


def handle(cfg: Config, attributes: Mapping[str, str], data: bytes, api: BillingApi, now: datetime) -> str:
    """Decide, then act. Returns the outcome: refused, ignored, would-detach, already-detached or detached."""
    verdict = decide(cfg, attributes, data, now)
    if verdict.action == "refuse":
        return "refused"
    if verdict.action == "ignore":
        return "ignored"
    if cfg.dry_run:
        return "would-detach"
    if not api.billing_enabled(cfg.project_id):
        return "already-detached"
    api.detach(cfg.project_id)
    if api.billing_enabled(cfg.project_id):
        raise DetachError(f"billing of {cfg.project_id} is still enabled after the detach call")
    return "detached"


class CloudBilling:
    """The two Cloud Billing API calls, over an authorized session (google.auth.transport.requests)."""

    def __init__(self, session: Any) -> None:
        self._session = session

    def _url(self, project_id: str) -> str:
        return f"{API}/projects/{project_id}/billingInfo"

    def billing_enabled(self, project_id: str) -> bool:
        resp = self._session.request("GET", self._url(project_id), json=None, timeout=TIMEOUT_S)
        resp.raise_for_status()
        return bool(resp.json().get("billingEnabled", False))

    def detach(self, project_id: str) -> None:
        # projects.updateBillingInfo with an empty billingAccountName removes the billing account from the project
        resp = self._session.request("PUT", self._url(project_id), json={"billingAccountName": ""}, timeout=TIMEOUT_S)
        resp.raise_for_status()


def _api() -> BillingApi:  # pragma: no cover - needs Google credentials
    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    credentials, _ = google.auth.default(scopes=[SCOPE])
    return CloudBilling(AuthorizedSession(credentials))


def _now() -> datetime:
    return datetime.now(UTC)


_SEVERITY = {"refused": "ERROR", "ignored": "INFO", "would-detach": "WARNING",
             "already-detached": "NOTICE", "detached": "CRITICAL"}  # fmt: skip


def _log(**fields: object) -> None:
    print(json.dumps(fields, default=str), flush=True)


@_cloud_event
def on_budget(cloud_event: Any) -> None:
    """Entry point: a Pub/Sub CloudEvent, ``data = {"message": {"data": <base64>, "attributes": {...}}}``."""
    try:
        cfg = load_config(os.environ)
    except ConfigError as exc:
        _log(severity="ERROR", outcome="refused", reason=str(exc))
        return
    event_data = getattr(cloud_event, "data", None)
    message = event_data.get("message") if isinstance(event_data, dict) else None
    attributes = message.get("attributes") if isinstance(message, dict) else None
    if not isinstance(message, dict) or not isinstance(attributes, dict | None):
        _log(severity="ERROR", outcome="refused", reason="not a Pub/Sub message event", dry_run=cfg.dry_run)
        return
    attributes = attributes or {}
    try:
        data = base64.b64decode(message.get("data", ""), validate=True)
    except (binascii.Error, ValueError, TypeError):
        _log(severity="ERROR", outcome="refused", reason="message data is not base64", dry_run=cfg.dry_run)
        return
    now = _now()
    verdict = decide(cfg, attributes, data, now)
    outcome = handle(cfg, attributes, data, _api(), now) if verdict.action == "detach" else (
        "refused" if verdict.action == "refuse" else "ignored"
    )
    # budget_id of the message: setup reads the real id from the first (refused) dry-run message
    _log(severity=_SEVERITY[outcome], outcome=outcome, reason=verdict.reason, project=cfg.project_id,
         cost=verdict.cost, limit=cfg.limit, currency=cfg.currency, dry_run=cfg.dry_run,
         budget_id=attributes.get("budgetId"))  # fmt: skip
