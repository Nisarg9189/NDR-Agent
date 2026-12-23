"""The model sees, and can run, only the tools named here.

Deep Agents adds file, to-do and subagent tools on its own. A customer must not be able to talk the
agent into using them, so they are hidden from the model and refused if it calls one anyway.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable
from typing import Any

from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
)
from langchain_core.messages import ToolMessage


class ToolFilterMiddleware(AgentMiddleware):
    def __init__(self, allowed: Iterable[str]) -> None:
        super().__init__()
        self._allowed = frozenset(allowed)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        kept = [
            tool
            for tool in request.tools
            if (tool.get("name") if isinstance(tool, dict) else tool.name) in self._allowed
        ]
        return await handler(request.override(tools=kept))

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[Any]],
    ) -> Any:
        name = request.tool_call["name"]
        if name in self._allowed:
            return await handler(request)
        return ToolMessage(
            "REFUSED: there is no such tool.",
            tool_call_id=str(request.tool_call["id"]),
            name=name,
            status="error",
        )
