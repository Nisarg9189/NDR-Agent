"""Retry a model call that failed for a passing reason; if it keeps failing, end the turn politely.

LangChain's model errors say themselves whether to retry (a Gemini 429 is one of them); other errors
are judged by HTTP status or transport failure. A model call changes
nothing outside, so repeating it is safe; tool calls are never replayed.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Iterator

import httpx
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    ModelRetryMiddleware,
)
from langchain_core.exceptions import ModelError
from langchain_core.messages import AIMessage
from langgraph.errors import GraphBubbleUp

_LOGGER = logging.getLogger(__name__)

#: `response_metadata["partial"]` on the note below: the app hands such a conversation to ops.
UNAVAILABLE = "model_unavailable"
UNAVAILABLE_NOTE = "Sorry, I could not process that just now. Our team will follow up with you."


def _chain(error: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def is_transient(error: Exception) -> bool:
    for cause in _chain(error):
        if isinstance(cause, ModelError) and cause.is_retryable:
            return True
        if isinstance(cause, httpx.TransportError | TimeoutError | ConnectionError):
            return True
        for name in ("status_code", "code"):
            status = getattr(cause, name, None)
            if isinstance(status, int) and (status in (408, 429) or 500 <= status < 600):
                return True
    return False


def model_retry(*, retries: int = 2, initial_delay: float = 1.0) -> ModelRetryMiddleware:
    """Short, since a customer is waiting."""
    return ModelRetryMiddleware(
        max_retries=retries,
        retry_on=is_transient,
        on_failure="error",
        initial_delay=initial_delay,
        max_delay=4.0,
    )


class ModelFailureBoundary(AgentMiddleware):
    """Sits outside the retry, so it sees only what the retry gave up on."""

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        try:
            return await handler(request)
        except GraphBubbleUp:
            raise
        except Exception as error:
            if not is_transient(error):
                raise
            _LOGGER.warning("[model] unavailable (%s)", type(error).__name__)
            note = AIMessage(UNAVAILABLE_NOTE, response_metadata={"partial": UNAVAILABLE})
            return ModelResponse(result=[note])
