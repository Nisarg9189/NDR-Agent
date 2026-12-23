"""Stop a model that keeps calling tools, with an answer a customer can be shown.

LangChain's `ModelCallLimitMiddleware` either raises or ends with its own technical English text.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from ndr_agent.middleware.today import DATE_NOTE

#: `response_metadata["partial"]` on the note below: the app hands such a conversation to ops.
CALL_LIMIT = "call_limit"
CALL_LIMIT_NOTE = "Sorry, I could not finish that. Our team will follow up with you."


def _calls_this_turn(messages: Sequence[BaseMessage]) -> int:
    calls = 0
    for message in reversed(messages):
        if isinstance(message, HumanMessage) and not str(message.id or "").startswith(DATE_NOTE):
            break
        calls += isinstance(message, AIMessage)
    return calls


class CallLimitMiddleware(AgentMiddleware):
    def __init__(self, limit: int) -> None:
        super().__init__()
        self._limit = limit

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        if _calls_this_turn(request.messages) < self._limit:
            return await handler(request)
        note = AIMessage(CALL_LIMIT_NOTE, response_metadata={"partial": CALL_LIMIT})
        return ModelResponse(result=[note])
