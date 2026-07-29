"""API tests using FastAPI's TestClient with a dependency-injected fake agent."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from agent.math_agent import MathAgent
from api.main import app, get_agent
from tests.conftest import FakeLLM


@pytest.fixture
def client() -> TestClient:
    fake_agent = MathAgent(
        llm=FakeLLM(
            tool_calls=[
                {
                    "name": "evaluate_arithmetic",
                    "args": {"expression": "2 + 2"},
                    "id": "call_1",
                    "type": "tool_call",
                }
            ],
            content="Two plus two is four.\nAnswer: 4",
        )
    )
    app.dependency_overrides[get_agent] = lambda: fake_agent
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def test_health(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_version(client: TestClient) -> None:
    resp = client.get("/version")
    assert resp.status_code == 200
    body = resp.json()
    assert body["name"]
    assert "version" in body
    assert "llm_configured" in body


def test_solve(client: TestClient) -> None:
    resp = client.post("/solve", json={"problem": "what is 2 + 2?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["result"] == "4"
    assert body["tool"] == "evaluate_arithmetic"


def test_solve_validation_error(client: TestClient) -> None:
    resp = client.post("/solve", json={"problem": ""})
    assert resp.status_code == 422


def test_chat(client: TestClient) -> None:
    resp = client.post("/chat", json={"message": "what is 2 + 2?"})
    assert resp.status_code == 200
    body = resp.json()
    assert "Answer: 4" in body["reply"]
    assert len(body["history"]) == 2


def test_asset_not_found(client: TestClient) -> None:
    resp = client.get("/assets/missing.png")
    assert resp.status_code == 404
