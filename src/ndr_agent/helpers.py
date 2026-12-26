"""A background helper: one model call in its own task, ending as a `TASK_DONE` event.

The harness `HelperRunner` for this app. The helper has the lead's masking, retries and metering
and no tools.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import uuid
from collections.abc import Callable

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from ndr_agent.harness import events as ev
from ndr_agent.harness.protocols import HelperResult
from ndr_agent.middleware.address import AddressMaskMiddleware
from ndr_agent.middleware.meter import UsageMeterMiddleware
from ndr_agent.middleware.model_retry import model_retry
from ndr_agent.middleware.pii import PhoneMaskMiddleware
from ndr_agent.redact import Span

_LOGGER = logging.getLogger(__name__)


class LocalHelpers:
    """One per process. `for_thread` gives the runner a conversation's tools use."""

    def __init__(
        self,
        model: BaseChatModel,
        bus: ev.EventBus,
        *,
        redact: Callable[[str], list[Span]] | None = None,
    ) -> None:
        self._model = model
        self._bus = bus
        self._redact = redact
        self._tasks: set[asyncio.Task[HelperResult]] = set()

    def for_thread(self, thread_id: str) -> _Runner:
        return _Runner(self, thread_id)

    async def drain(self) -> None:
        """Wait for the helpers already started (shutdown, tests)."""
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)
            await asyncio.sleep(0)  # as in `EventBus.drain`

    def _spawn(self, thread_id: str, brief: str) -> tuple[str, asyncio.Task[HelperResult]]:
        task_id = f"t-{uuid.uuid4().hex[:6]}"
        # A clean context: the helper is not part of the turn that started it.
        task = asyncio.get_running_loop().create_task(
            self._run(task_id, thread_id, brief), context=contextvars.Context()
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task_id, task

    async def _run(self, task_id: str, thread_id: str, brief: str) -> HelperResult:
        middleware: list[AgentMiddleware] = [PhoneMaskMiddleware()]
        if self._redact:
            middleware.append(AddressMaskMiddleware(self._redact))
        middleware += [model_retry(), UsageMeterMiddleware(bus=self._bus)]
        try:
            helper = create_agent(self._model, tools=[], middleware=middleware)
            state = await helper.ainvoke(
                {"messages": [HumanMessage(brief)]},
                config={"configurable": {"thread_id": thread_id}},
            )
            result = HelperResult(task_id, "done", report=state["messages"][-1].text)
        except Exception as error:  # noqa: BLE001 - a failed review costs nothing but itself
            _LOGGER.warning("[helpers] %s failed: %s", task_id, type(error).__name__)
            result = HelperResult(task_id, "failed", error=type(error).__name__)
        kind = ev.TASK_DONE if result.ok else ev.TASK_FAILED
        self._bus.publish(ev.Event(kind, thread_id, task_id, text=result.report or result.error))
        return result


class _Runner:
    def __init__(self, helpers: LocalHelpers, thread_id: str) -> None:
        self._helpers = helpers
        self._thread_id = thread_id

    async def start(
        self, brief: str, *, effort: str, label: str = "", wave: str | None = None
    ) -> str:
        return self._helpers._spawn(self._thread_id, brief)[0]

    async def run(
        self, brief: str, *, effort: str, label: str = "", wave: str | None = None
    ) -> HelperResult:
        return await self._helpers._spawn(self._thread_id, brief)[1]
