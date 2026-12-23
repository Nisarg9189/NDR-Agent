"""Phone numbers are masked in what the model, and so its provider's logs, receives.

The mask is applied to each request, not written into the saved history: LangChain's
`PIIMiddleware` rewrites history by message id, and under Deep Agents a message that arrived
without one is kept, with the masked copy added beside it.

Only phone numbers: a street address cannot be told from other text by a pattern, and the model has
to read a new address to save it. Model calls Deep Agents makes on its own, to summarize a very
long history, do not pass through here.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, BaseMessage

from ndr_agent.harness.privacy import mask


def _masked(message: BaseMessage) -> BaseMessage:
    changes: dict = {"content": mask(message.content)}
    if isinstance(message, AIMessage):
        changes["tool_calls"] = [
            {**call, "args": mask(call["args"])} for call in message.tool_calls
        ]
    return message.model_copy(update=changes)


class PhoneMaskMiddleware(AgentMiddleware):
    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await handler(request.override(messages=[_masked(m) for m in request.messages]))
