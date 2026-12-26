"""What LangSmith is told about a chat: each step's name, time and kind of error, never its words.

A turn is traced from outside the masking, so its text still holds the customer's phone and address.
"""

from __future__ import annotations

from typing import Any

from langsmith.run_trees import get_cached_client
from langsmith.utils import tracing_is_enabled


def hide_chat_text() -> None:
    """Call before the first turn: LangChain then reports through this client."""
    if tracing_is_enabled():
        client = get_cached_client(hide_inputs=True, hide_outputs=True, anonymizer=_error_type)
        if not (client._hide_inputs is True and client._hide_outputs is True):
            raise RuntimeError("LangSmith was in use before its client could be set up")


def _error_type(found: dict[str, Any]) -> dict[str, Any]:
    """An error's text can quote what the customer wrote, so only its type is kept."""
    if set(found) == {"error"}:
        return {"error": str(found["error"]).partition("(")[0][:80]}
    return found
