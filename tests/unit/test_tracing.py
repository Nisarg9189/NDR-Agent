from __future__ import annotations

import pytest
from langsmith import run_trees
from langsmith.utils import get_env_var

from ndr_agent.tracing import hide_chat_text


def test_langsmith_gets_no_words_of_a_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "x")
    monkeypatch.setattr(run_trees, "_CLIENT", None)
    get_env_var.cache_clear()
    try:
        hide_chat_text()
        said = "Flat 302, Shanti Apartments, 9812345670"
        sent = run_trees.get_cached_client()._run_transform(
            {
                "name": "turn",
                "run_type": "chain",
                "inputs": {"text": said},
                "outputs": {"text": said},
                "error": f"ValidationError('line1: {said}')Traceback: {said}",
            }
        )
    finally:
        get_env_var.cache_clear()
    assert "Shanti" not in str(sent) and "9812345670" not in str(sent)
    assert sent["name"] == "turn" and sent["error"] == "ValidationError"
