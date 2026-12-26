"""Each turn starts with a note of today's date in India, so "kal" and "parso" mean real days, of
the days and slots that can be booked, and of the language to answer in: the model otherwise follows whatever
the customer typed last.

It is a message after the customer's, not part of the system prompt, which would then change every
turn and lose the cached prefix.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain_core.messages import HumanMessage

from ndr_agent.changes import DAYS_AHEAD, IST, LAST_HOUR, open_slots
from ndr_agent.messages import OPENING

#: A date note's id starts with this, so code looking for what the customer said can skip it.
DATE_NOTE = "today:"

_ANSWER_IN = {
    "en": "English",
    "hi": "Hindi, in Devanagari script",
    "hinglish": "Hinglish: Hindi in Roman letters (a-z), with no Devanagari at all",
    "ta": "Tamil, in Tamil script",
}


def is_ours(message: Any) -> bool:
    """Whether we wrote this "human" message: the date note, or the line that opens a chat."""
    return isinstance(message, HumanMessage) and (
        str(message.id or "").startswith(DATE_NOTE) or message.text == OPENING
    )


class TodayMiddleware(AgentMiddleware):
    def __init__(
        self,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        languages: Sequence[str] = tuple(_ANSWER_IN),
        opened_in: str | None = None,
        follows: bool = False,
    ) -> None:
        """`languages` the brand offers; the first one is used when the chat's is not among them.
        `opened_in` is the chat's: the one on the customer's record, or one they asked for since.
        With none on record it `follows` what they write."""
        super().__init__()
        self._languages = languages
        self._opened_in = opened_in
        self._follows = follows
        self._clock = clock

    def before_model(self, state: AgentState[Any], runtime: Any) -> dict[str, Any] | None:
        newest = next((m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None)
        if newest is None or str(newest.id or "").startswith(DATE_NOTE):
            return None
        now = self._clock().astimezone(IST)
        note = f"[Today is {now:%A %Y-%m-%d} in India. The time is {now:%H:%M}."
        # Left to count the days itself, the model offered a Monday that was four days away.
        # Not told the slots, it offered this morning's at noon.
        days = ", ".join(
            f"{day:%A %Y-%m-%d}"
            + ("" if len(slots) == len(LAST_HOUR) else f" ({' or '.join(slots)} only)")
            for day, slots in open_slots(now).items()
        )
        late = now.date() + timedelta(days=DAYS_AHEAD + 1)
        note += (
            f" The only days a delivery can be booked for: {days}. Offer no other day: a Sunday "
            f"cannot be booked, and {late:%A %Y-%m-%d} and later are too far ahead, also when "
            "they ask for a Sunday."
        )
        if self._opened_in:
            note += f" {self._answer_in(self._opened_in)}"
        note += "]"
        return {"messages": [HumanMessage(note, id=f"{DATE_NOTE}{newest.id or uuid.uuid4().hex}")]}

    def _answer_in(self, language: str) -> str:
        if language not in self._languages:
            language = self._languages[0]
        note = f"Answer in {_ANSWER_IN[language]}"
        others = "; ".join(_ANSWER_IN[other] for other in self._languages if other != language)
        if not others:
            return f"{note}."
        if self._follows:
            offered = "; ".join(_ANSWER_IN[language] for language in self._languages)
            return (
                "Judge the language of the customer's newest message yourself, by its words and "
                f"not by what was said before, and answer in that one: {offered}. Hindi words "
                "typed in Roman letters, however short or misspelt, are Hinglish. If they ask for "
                "one of these by name, answer in that one. If the message shows none, as in "
                f'"1", "ok" or an address, or it is another language, {note[0].lower()}{note[1:]}.'
            )
        return (
            f"{note}, whatever language the customer writes in. Writing in another language is not "
            "asking for it. Only if the newest message asks you to use another one, by its name "
            f'("Hindi", "reply in English"), answer in that one from then on: {others}.'
        )
