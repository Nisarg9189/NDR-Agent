"""Each turn starts with a note of today's date in India, so "kal" and "parso" mean real days.

It is a message after the customer's, not part of the system prompt, which would then change every
turn and lose the cached prefix.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain_core.messages import HumanMessage

IST = ZoneInfo("Asia/Kolkata")
#: A date note's id starts with this, so code looking for what the customer said can skip it.
DATE_NOTE = "today:"


class TodayMiddleware(AgentMiddleware):
    def __init__(self, *, clock: Callable[[], datetime] = lambda: datetime.now(UTC)) -> None:
        super().__init__()
        self._clock = clock

    def before_model(self, state: AgentState[Any], runtime: Any) -> dict[str, Any] | None:
        newest = next((m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None)
        if newest is None or str(newest.id or "").startswith(DATE_NOTE):
            return None
        now = self._clock().astimezone(IST)
        note = f"[Today is {now:%A %Y-%m-%d} in India. The time is {now:%H:%M}.]"
        return {"messages": [HumanMessage(note, id=f"{DATE_NOTE}{newest.id or uuid.uuid4().hex}")]}
