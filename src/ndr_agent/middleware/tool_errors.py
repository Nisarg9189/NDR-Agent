"""A tool that crashes comes back to the model as an error, not a dead conversation."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.errors import GraphBubbleUp

_LOGGER = logging.getLogger(__name__)

#: A crash can come after a write, so the model must not claim either way.
FAILED = (
    "NOT CONFIRMED: the action failed ({kind}). Do not tell the customer it is done; say our team "
    "will confirm it."
)


class ToolErrorBoundary(AgentMiddleware):
    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[Any]],
    ) -> Any:
        try:
            return await handler(request)
        except GraphBubbleUp:
            raise
        except Exception as error:  # noqa: BLE001 - one failed tool must not end the run
            # The class only: an error's text can carry the customer's details.
            kind = type(error).__name__
            name = request.tool_call["name"]
            _LOGGER.warning("[%s] raised %s", name, kind)
            return ToolMessage(
                FAILED.format(kind=kind),
                tool_call_id=str(request.tool_call["id"]),
                name=name,
                status="error",
            )
