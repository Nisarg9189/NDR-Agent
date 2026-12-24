"""The messages our code sends itself: the right language, and nothing left out in any of them."""

from __future__ import annotations

import re
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from ndr_agent import messages
from ndr_agent.middleware.reply_check import promises
from tests.fake_tms import FakeTms
from tests.unit.test_duplicates import _runtime

SCRIPT = {"hi": r"[\u0900-\u097f]{3}", "ta": r"[\u0b80-\u0bff]{3}"}
REASONS = [*messages._WHY["en"], "SOMETHING_NEW"]


def _ndr(language: str | None, city: str = "Pune") -> dict[str, Any]:
    return {
        "ndr_id": "N1",
        "awb": "DLV0001",
        "brand": "Plum",
        "reason_code": "ADDRESS_ISSUE",
        "customer": {"phone": "9000000001", "preferred_language": language},
        "address": {"city": city},
    }


@pytest.mark.parametrize("language", ["en", "hi", "hinglish", "ta"])
def test_every_message_exists_in_every_language(language: str) -> None:
    first = [messages.first(language, brand="Plum", reason_code=r) for r in REASONS]
    reminder = messages.reminder(language, brand="Plum")
    assert len(set(first)) == len(REASONS) - 1  # an unknown reason reads like no reason
    for text in [*first, reminder]:
        assert "Plum" in text and "STOP" in text and "{" not in text and not promises(text)
        assert re.search(SCRIPT.get(language, "[a-z]"), text)
    for fixed in (messages.GOODBYE, messages.TOO_LONG, messages.UNAVAILABLE):
        assert re.search(SCRIPT.get(language, "[a-z]"), fixed[language])
    assert "{" not in messages.first(language, brand="", reason_code="")


@pytest.mark.parametrize(
    ("language", "city", "expected"),
    [
        ("ta", "Pune", ("ta", False)),
        ("HI", "Chennai", ("hi", False)),
        (None, "Chennai", ("ta", True)),
        (None, "New Delhi", ("hi", True)),
        (None, "Bengaluru", ("en", True)),
        (None, "Elsewhere", ("en", True)),
        ("mr", "Mumbai", ("hi", True)),
    ],
)
def test_the_language_on_record_and_then_the_city_s(
    language: str | None, city: str, expected: tuple[str, bool]
) -> None:
    assert messages.language_of(_ndr(language, city)) == expected


def test_only_a_guess_adds_a_line_in_english() -> None:
    known = messages.first("ta", brand="Plum", reason_code="")
    guess = messages.first("ta", brand="Plum", reason_code="", guessed=True)
    assert "English: your Plum order" in guess and "English: your" not in known


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("kal subah bhej do", "hinglish"),
        ("Please deliver it tomorrow", "en"),
        ("கொரியர் வரவில்லை", "ta"),
        ("कल भेज दो", "hi"),
        ("ok", None),
        ("STOP", None),
        ("Flat 302, Shanti Residency, MG Road, Pune 411001", None),
    ],
)
def test_the_language_a_customer_writes(text: str, language: str | None) -> None:
    assert messages.written_in(text) == language


async def test_a_word_like_ok_does_not_change_the_language() -> None:
    async with _runtime(FakeTms(), AIMessage("Kaunsa din?")) as runtime:
        chat, first = await runtime.start("k", _ndr("ta"))
        assert re.search(SCRIPT["ta"], first[0])
        await runtime.reply(chat.id, "ok")  # says nothing about the language
        assert (await runtime.conversations.get(chat.id)).language == "ta"


async def test_our_own_messages_switch_with_the_customer() -> None:
    script = [AIMessage("Kaunsa din?")]
    async with _runtime(FakeTms(), *script) as runtime:
        chat, _ = await runtime.start("k", _ndr("en"))
        await runtime.reply(chat.id, "kal ghar pe nahi hoon")
        await runtime._owners[chat.id].due(chat.id, "remind")
        said = [m.text for m in await runtime.conversations.messages(chat.id)]
        assert said[-1] == messages.reminder("hinglish", brand="Plum")
        assert await runtime.reply(chat.id, "STOP") == [messages.GOODBYE["hinglish"]]


async def test_a_failed_turn_is_explained_in_their_language() -> None:
    async with _runtime(FakeTms(), *[ValueError("model down")] * 9) as runtime:
        chat, _ = await runtime.start("k", _ndr("hi"))
        assert await runtime.reply(chat.id, "नमस्ते") == [messages.UNAVAILABLE["hi"]]
        assert (await runtime.conversations.get(chat.id)).status == "human"
