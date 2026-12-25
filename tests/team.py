"""Signing in to the console in tests."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

EMAIL, PASSWORD = "desk@example.com", "a-long-password"
#: The headers of a signed-in person, filled in when a `TeamClient` starts.
TEAM: dict[str, str] = {}


def set_sign_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NDR_OPS_EMAIL", EMAIL)
    monkeypatch.setenv("NDR_OPS_PASSWORD", PASSWORD)


def sign_in(client: TestClient, email: str = EMAIL, password: str = PASSWORD) -> dict[str, str]:
    answer = client.post("/api/ops/sign-in", json={"email": email, "password": password})
    return {"Authorization": f"Bearer {answer.raise_for_status().json()['token']}"}


class TeamClient(TestClient):
    def __enter__(self) -> TeamClient:
        super().__enter__()
        TEAM.update(sign_in(self))
        return self
