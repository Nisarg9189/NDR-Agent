"""Reading a day and slot back, in each language. Today is Tuesday 22 December 2026."""

from __future__ import annotations

from datetime import date

import pytest

from ndr_agent.adapters.conversations import Message
from ndr_agent.readback import was_read_back

TODAY = date(2026, 12, 22)
TOMORROW, AFTER = date(2026, 12, 23), date(2026, 12, 24)


def _chat(*said: tuple[str, str]) -> list[Message]:
    return [Message(seq=i, sender=s, text=t, at="") for i, (s, t) in enumerate(said, 1)]


def _asked(question: str, day: date, slot: str) -> bool:
    return was_read_back(_chat(("agent", question), ("customer", "ok")), day, slot, TODAY)


@pytest.mark.parametrize(
    ("question", "day", "slot"),
    [
        (
            "Reschedule for tomorrow, Wednesday (2026-12-23), in the evening slot?",
            TOMORROW,
            "evening",
        ),
        ("The day after tomorrow in the morning, correct?", AFTER, "morning"),
        ("Thursday, 24th Dec, afternoon?", AFTER, "afternoon"),
        ("Kya hum kal shaam ko bhej dein?", TOMORROW, "evening"),
        ("Parso (24 Dec) dopahar mein, theek hai?", AFTER, "afternoon"),
        ("क्या हम कल शाम को भेज दें?", TOMORROW, "evening"),
        ("परसों, 24 दिसंबर को सुबह, ठीक है?", AFTER, "morning"),
        ("நாளை மாலையில் அனுப்பலாமா?", TOMORROW, "evening"),
        ("நாளை மறுநாள் காலை சரியா?", AFTER, "morning"),
        ("Evening slot, shall I go ahead?", TOMORROW, "evening"),
    ],
)
def test_a_choice_read_back_counts(question: str, day: date, slot: str) -> None:
    assert _asked(question, day, slot)


@pytest.mark.parametrize(
    ("question", "day", "slot"),
    [
        ("Which slot: morning, afternoon or evening?", TOMORROW, "evening"),
        ("Tomorrow morning?", TOMORROW, "evening"),
        ("Tomorrow evening?", AFTER, "evening"),
        ("The day after tomorrow, evening?", TOMORROW, "evening"),
        ("परसों शाम?", TOMORROW, "evening"),
        ("நாளை மறுநாள் மாலை?", TOMORROW, "evening"),
        ("What would you like us to do?", TOMORROW, "evening"),
        ("क्या आपको कल शामिल करें?", TOMORROW, "evening"),
    ],
)
def test_another_question_does_not(question: str, day: date, slot: str) -> None:
    assert not _asked(question, day, slot)


def test_the_customer_has_to_answer_first_and_may_ask_something_in_between() -> None:
    said = [("customer", "tomorrow evening"), ("agent", "Tomorrow evening?")]
    assert not was_read_back(_chat(*said), TOMORROW, "evening", TODAY)
    said += [
        ("customer", "how much do I pay?"),
        ("agent", "649 rupees in cash. Shall I go ahead?"),
        ("customer", "yes"),
    ]
    assert was_read_back(_chat(*said), TOMORROW, "evening", TODAY)
