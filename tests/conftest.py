from __future__ import annotations

import os

import pytest

from ndr_agent.adapters import tms


@pytest.fixture(autouse=True)
def _own_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """The TMS limit is per key for the whole process, and tests reuse keys."""
    monkeypatch.setattr(tms, "_LIMITERS", {})


@pytest.fixture(autouse=True)
def _own_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never use the real database, keys or tracing, even when run with the app's `.env`.
    Model folders and the test database are for tests, so they stay."""
    for name in list(os.environ):
        if name == "NDR_TEST_DATABASE_URL" or name.endswith("_MODEL"):
            continue
        if name == "DATABASE_URL" or name.startswith(("NDR_", "LANGSMITH_", "LANGCHAIN_")):
            monkeypatch.delenv(name)
    monkeypatch.delenv("NDR_MODEL", raising=False)
