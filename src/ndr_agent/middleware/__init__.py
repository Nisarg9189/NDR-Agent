"""The lead agent's middleware, in the order it runs (first is outermost)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime

from langchain.agents.middleware import AgentMiddleware

from ndr_agent.harness import events as ev
from ndr_agent.middleware.address import AddressMaskMiddleware
from ndr_agent.middleware.call_limit import CallLimitMiddleware
from ndr_agent.middleware.meter import UsageMeterMiddleware
from ndr_agent.middleware.model_retry import ModelFailureBoundary, model_retry
from ndr_agent.middleware.pii import PhoneMaskMiddleware
from ndr_agent.middleware.reply_check import ReplyCheckMiddleware
from ndr_agent.middleware.today import TodayMiddleware
from ndr_agent.middleware.tool_errors import ToolErrorBoundary
from ndr_agent.middleware.tool_filter import ToolFilterMiddleware
from ndr_agent.redact import Span

#: Model calls one customer message may take.
MODEL_CALLS_PER_TURN = 6


def build_middleware(
    tool_names: Iterable[str],
    *,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    bus: ev.EventBus | None = None,
    redact: Callable[[str], list[Span]] | None = None,
    languages: Sequence[str] | None = None,
    opened_in: str | None = None,
    follows: bool = False,
) -> list[AgentMiddleware]:
    """`redact` finds addresses to hide from the model; None sends them as typed."""
    return [
        CallLimitMiddleware(MODEL_CALLS_PER_TURN),
        ToolFilterMiddleware(tool_names),
        ToolErrorBoundary(),
        PhoneMaskMiddleware(),
        *([AddressMaskMiddleware(redact)] if redact else []),
        TodayMiddleware(
            clock=clock,
            opened_in=opened_in,
            follows=follows,
            **({"languages": languages} if languages else {}),
        ),
        ReplyCheckMiddleware(),
        ModelFailureBoundary(),
        model_retry(),
        UsageMeterMiddleware(bus=bus),
    ]
