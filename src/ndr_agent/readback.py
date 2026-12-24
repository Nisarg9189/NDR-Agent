"""Whether the agent has read a day and slot back to the customer, in any of its languages.

The model is told to wait for a yes and sometimes booked at once. Code cannot judge a yes in four
languages, but it can see that the choice was put to the customer and that they have answered since.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import date, timedelta

from ndr_agent.adapters.conversations import Message


def _words(latin: str, devanagari: str, tamil: str) -> re.Pattern[str]:
    """Whole words, except in Tamil, where endings are joined on. `\\b` does not see where a
    Devanagari word ends: its vowel signs do not count as letters."""
    return re.compile(
        rf"\b(?:{latin})\b|(?<![\u0900-\u097f])(?:{devanagari})(?![\u0900-\u097f])|{tamil}",
        re.IGNORECASE,
    )


_SLOTS = {
    "morning": _words("morning|subah|savere|savera", "सुबह|सवेरे|मॉर्निंग", "காலை"),
    "afternoon": _words("afternoon|dopahar|dophar|dopehar", "दोपहर|आफ्टरनून", "மதிய|பிற்பகல்"),
    "evening": _words("evening|shaam|sham|shyam", "शाम|इवनिंग|ईवनिंग", "மாலை"),
}
#: Days from today. The day after tomorrow comes first: it holds the word for tomorrow.
_RELATIVE = {
    2: _words(
        "day after tomorrow|parso|parson|parsoon", "परसों|परसो", "நாளை\\s*மறுநாள்|நாளை\\s*மறுதினம்"
    ),
    1: _words("tomorrow|kal", "कल", "நாளை"),
    0: _words("today|aaj", "आज", "இன்று|இன்றைக்கு"),
}
_WEEKDAYS = (
    _words("monday|mon|somvar|somwar", "सोमवार", "திங்கள்"),
    _words("tuesday|tue|mangalvar|mangalwar", "मंगलवार", "செவ்வாய்"),
    _words("wednesday|wed|budhvar|budhwar", "बुधवार", "புதன்"),
    _words("thursday|thu|guruvar|guruwar", "गुरुवार|गुरूवार", "வியாழ"),
    _words("friday|fri|shukravar|shukrawar", "शुक्रवार", "வெள்ளி"),
    _words("saturday|sat|shanivar|shaniwar", "शनिवार", "சனி"),
    _words("sunday|sun|ravivar|raviwar", "रविवार", "ஞாயிறு"),
)


def _days(text: str, today: date) -> set[date]:
    """The days from today to a week on that `text` names."""
    found = set()
    for offset, words in _RELATIVE.items():
        text, times = words.subn(" ", text)
        if times:
            found.add(today + timedelta(days=offset))
    for offset in range(7):
        day = today + timedelta(days=offset)
        if _WEEKDAYS[day.weekday()].search(text) or re.search(
            rf"(?<!\d)0?{day.day}(?:st|nd|rd|th)?(?!\w)", text
        ):
            found.add(day)
    return found


def was_read_back(messages: Sequence[Message], day: date, slot: str, today: date) -> bool:
    """Whether the last choice put to the customer was this one, and they have answered it."""
    answered = max((m.seq for m in messages if m.sender == "customer"), default=0)
    for message in reversed(messages):
        if message.sender != "agent" or message.seq > answered:
            continue
        slots = {name for name, words in _SLOTS.items() if words.search(message.text)}
        # None is about something else; all three is the question which one they want.
        if not slots or len(slots) == len(_SLOTS):
            continue
        days = _days(message.text, today)
        # A day we cannot read is let through: refusing would ask the customer the same thing twice.
        return slot in slots and (not days or day in days)
    return False
