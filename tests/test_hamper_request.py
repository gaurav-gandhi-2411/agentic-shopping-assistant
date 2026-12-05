"""Hamper requests are a PRODUCT DECISION (docs/fashion-allowlist.md Amendment 2): no hampers, a
fixed notice, no agent / LLM call, on both REST and the WebSocket stream path. Hermetic.
"""
from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

import api.deps as deps
from api.main import app
from api.session import InMemorySessionStore
from src.agents.hamper_request import HAMPER_NOTICE, hamper_result, is_hamper_request

MINIMAL_CONFIG = {
    "agent": {"max_iterations": 3},
    "memory": {"recent_turns": 6, "summary_trigger_turns": 12},
}


class _ExplodingAgent:
    """Any invocation fails the test: a hamper turn must never reach the agent."""

    def invoke(self, state: dict, **kwargs: Any) -> dict[str, Any]:
        raise AssertionError("agent.invoke must not run for a hamper request")


class _NormalAgent:
    def invoke(self, state: dict, **kwargs: Any) -> dict[str, Any]:
        return {
            "messages": state.get("messages", []),
            "retrieved_items": [],
            "filters": {},
            "tool_calls": [],
            "final_answer": "normal reply",
            "iteration": 1,
            "new_items_this_turn": False,
            "out_of_catalogue": False,
            "excluded_colours": None,
        }


@pytest.fixture(autouse=True)
def _deps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(deps, "_session_store", InMemorySessionStore())
    monkeypatch.setattr(deps, "_llm", object())
    monkeypatch.setattr(deps, "_config", MINIMAL_CONFIG)
    monkeypatch.setenv("JWT_VERIFICATION_DISABLED", "true")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "10000")


@pytest.fixture
def client() -> TestClient:
    return TestClient(app, raise_server_exceptions=True)


def _use(monkeypatch: pytest.MonkeyPatch, agent: Any) -> None:
    monkeypatch.setattr(deps, "get_agent_factory", lambda: (lambda memory, streaming=False: agent))


class TestDetector:
    @pytest.mark.parametrize(
        "msg",
        [
            "bridal hamper",
            "Diwali gift hamper for my sister",
            "show me HAMPERS",
            "gift-hamper ideas",
            "a hamper box for rakhi",
        ],
    )
    def test_hamper_requests_are_detected(self, msg: str) -> None:
        assert is_hamper_request(msg)

    @pytest.mark.parametrize(
        "msg",
        [
            "lehenga for sangeet",
            "gift card for anniversary",
            "gift for my brother",
            "sherwani for groom",
            "hampered by the rain, what should I wear",
            "",
        ],
    )
    def test_other_queries_are_not(self, msg: str) -> None:
        assert not is_hamper_request(msg)

    def test_non_string_is_not_a_request(self) -> None:
        assert not is_hamper_request(None)
        assert not is_hamper_request(42)

    def test_notice_says_what_the_store_shows(self) -> None:
        assert "clothing, footwear and jewellery" in HAMPER_NOTICE

    def test_result_has_no_cards_and_keeps_context(self) -> None:
        state = {"messages": [{"role": "user", "content": "hamper"}], "retrieved_items": [{"a": 1}]}
        r = hamper_result(state)
        assert r["final_answer"] == HAMPER_NOTICE
        assert r["new_items_this_turn"] is False
        assert r["retrieved_items"] == [{"a": 1}]
        assert r["messages"][-1] == {"role": "assistant", "content": HAMPER_NOTICE}


class TestRest:
    def test_hamper_request_returns_the_notice_without_the_agent(
        self, monkeypatch: pytest.MonkeyPatch, client: TestClient
    ) -> None:
        _use(monkeypatch, _ExplodingAgent())
        resp = client.post("/chat", json={"message": "bridal hamper"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["response"] == HAMPER_NOTICE
        assert body["items"] == []
        assert body["new_items_this_turn"] is False

    def test_a_normal_query_still_reaches_the_agent(
        self, monkeypatch: pytest.MonkeyPatch, client: TestClient
    ) -> None:
        _use(monkeypatch, _NormalAgent())
        assert client.post("/chat", json={"message": "red kurta"}).json()["response"] == "normal reply"


class TestWebSocket:
    def _turn(self, client: TestClient, message: str) -> list[dict]:
        frames: list[dict] = []
        with client.websocket_connect("/chat/stream") as ws:
            ws.send_json({"type": "user_message", "message": message})
            while True:
                frame = ws.receive_json()
                frames.append(frame)
                if frame["type"] in ("done", "error", "cancelled"):
                    return frames

    def test_hamper_request_streams_the_notice_without_the_agent_or_items(
        self, monkeypatch: pytest.MonkeyPatch, client: TestClient
    ) -> None:
        _use(monkeypatch, _ExplodingAgent())
        frames = self._turn(client, "diwali gift hamper")
        kinds = [f["type"] for f in frames]
        assert "items" not in kinds
        assert "".join(f["text"] for f in frames if f["type"] == "token") == HAMPER_NOTICE
        assert kinds[-1] == "done"

    def test_a_normal_query_still_reaches_the_agent(
        self, monkeypatch: pytest.MonkeyPatch, client: TestClient
    ) -> None:
        _use(monkeypatch, _NormalAgent())
        frames = self._turn(client, "red kurta")
        assert "".join(f["text"] for f in frames if f["type"] == "token") == "normal reply"
