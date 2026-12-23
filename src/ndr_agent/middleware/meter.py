"""Every model call's usage on the harness bus, for the cost per rescued shipment."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage
from langgraph.config import get_config

from ndr_agent.harness import events as ev
from ndr_agent.harness.meter import LEAD, cost_of

_LOGGER = logging.getLogger(__name__)


class UsageMeterMiddleware(AgentMiddleware):
    """Place it last, so it sees each real response, including ones a retry produced."""

    def __init__(self, *, bus: ev.EventBus | None = None) -> None:
        super().__init__()
        self._bus = bus or ev.BUS

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        response = await handler(request)
        try:
            model = getattr(request.model, "model", None) or getattr(
                request.model, "model_name", ""
            )
            for message in response.result:
                if isinstance(message, AIMessage) and message.usage_metadata:
                    self._publish(message, str(model or ""))
        except Exception as error:  # noqa: BLE001 - metering never costs the call
            _LOGGER.warning("[meter] usage not recorded: %s", type(error).__name__)
        return response

    def _publish(self, message: AIMessage, model: str) -> None:
        thread_id = str((get_config().get("configurable") or {}).get("thread_id") or "")
        if not thread_id:
            return
        usage = dict(message.usage_metadata or {})
        name = str(message.response_metadata.get("model_name") or model)
        data = {"model": name, "role": LEAD, "usage": usage}
        try:
            cost = cost_of(usage, name)
        except KeyError:  # a model with no listed price: its tokens still count
            data |= {"usd": 0.0, "priced": False, "input_tokens": usage.get("input_tokens", 0)}
        else:
            data |= {
                "usd": cost.usd,
                "cache_read": cost.cache_read,
                "cache_write": cost.cache_write,
                "input_tokens": cost.input_tokens,
                "output_tokens": cost.output_tokens,
            }
        text = f"${data['usd']:.4f}, {data['input_tokens']:,} tokens in"
        self._bus.publish(ev.Event(ev.USAGE, thread_id, LEAD, label=LEAD, text=text, data=data))
