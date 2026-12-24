"""Each turn starts with a note of today's date in India, so "kal" and "parso" mean real days, and
of the language to answer in: after our Hindi opening the model answered Hinglish in Devanagari.

It is a message after the customer's, not part of the system prompt, which would then change every
turn and lose the cached prefix.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain_core.messages import HumanMessage

from ndr_agent.messages import written_in

IST = ZoneInfo("Asia/Kolkata")
#: A date note's id starts with this, so code looking for what the customer said can skip it.
DATE_NOTE = "today:"

_ANSWER_IN = {
    "en": "English",
    "hi": "Hindi, in Devanagari script",
    "hinglish": "Hinglish: Hindi in Roman letters (a-z), with no Devanagari at all",
    "ta": "Tamil, in Tamil script",
}


def _customers_language(messages: list[Any]) -> str | None:
    """That of their latest message that shows one: "ok" or an address does not."""
    said = (
        m.text
        for m in reversed(messages)
        if isinstance(m, HumanMessage) and not str(m.id or "").startswith(DATE_NOTE)
    )
    return next(filter(None, map(written_in, said)), None)


class TodayMiddleware(AgentMiddleware):
    def __init__(
        self,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        languages: Sequence[str] = tuple(_ANSWER_IN),
    ) -> None:
        """`languages` the brand offers; the first one answers a customer who writes another."""
        super().__init__()
        self._languages = languages
        self._clock = clock

    def before_model(self, state: AgentState[Any], runtime: Any) -> dict[str, Any] | None:
        newest = next((m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None)
        if newest is None or str(newest.id or "").startswith(DATE_NOTE):
            return None
        now = self._clock().astimezone(IST)
        note = f"[Today is {now:%A %Y-%m-%d} in India. The time is {now:%H:%M}."
        if language := _customers_language(state["messages"]):
            if language not in self._languages:
                language = self._languages[0]
            note += f" Answer in {_ANSWER_IN[language]}."
        note += "]"
        return {"messages": [HumanMessage(note, id=f"{DATE_NOTE}{newest.id or uuid.uuid4().hex}")]}
