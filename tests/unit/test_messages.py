"""The messages our code sends itself: the right language, and nothing left out in any of them."""

from __future__ import annotations

import re
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langgraph.store.memory import InMemoryStore

from ndr_agent import messages
from ndr_agent.middleware.reply_check import promises
from ndr_agent.runtime import open_runtime
from tests.fake_tms import FakeTms
from tests.unit.test_api import _model
from tests.unit.test_duplicates import _runtime

ALL = ("reschedule", "address", "landmark", "prepaid", "return")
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
    ("on_record", "expected"), [("ta", "ta"), ("HI", "hi"), (None, None), ("mr", None)]
)
def test_the_language_on_record(on_record: str | None, expected: str | None) -> None:
    assert messages.on_record(_ndr(on_record)) == expected


def test_the_first_message_says_how_to_get_another_language() -> None:
    text = messages.first("en", brand="Plum", reason_code="")
    assert "For another language, reply Hindi (हिंदी), Hinglish or Tamil (தமிழ்)." in text
    assert "language" not in messages.first("en", brand="Plum", reason_code="", languages=("en",))


@pytest.mark.parametrize("language", ["en", "hi", "hinglish", "ta"])
def test_the_first_message_says_what_the_courier_wrote(language: str) -> None:
    def first(remark: str) -> str:
        return messages.first(language, brand="Plum", reason_code="ADDRESS_ISSUE", remark=remark)

    known = [first(remark.capitalize()) for remark in messages._REMARKED["en"]]
    assert len({*known, first("")}) == len(messages._REMARKED["en"]) + 1
    for text in known:
        assert re.search(SCRIPT.get(language, "[a-z]"), text) and not promises(text)
    # Anything we have not written out ourselves is never passed on.
    assert first("Rude customer, call 9000000001") == first("")


@pytest.mark.parametrize(
    ("reason", "allowed", "cash", "expected"),
    [
        ("CUSTOMER_NOT_REACHABLE", ALL, True, ["reschedule", "address", "prepaid"]),
        ("CUSTOMER_NOT_REACHABLE", ALL, False, ["reschedule", "address"]),
        ("CUSTOMER_REFUSED", ALL, True, ["reschedule", "return"]),
        ("ADDRESS_ISSUE", ALL, True, ["address", "landmark", "reschedule"]),
        ("COD_NOT_READY", ("reschedule",), True, ["reschedule"]),
        ("SOMETHING_NEW", ALL, True, ["reschedule", "address", "prepaid"]),
        ("ADDRESS_ISSUE", ("return",), True, ["return"]),  # all this brand can do
        ("COD_NOT_READY", ("prepaid",), False, []),
    ],
)
def test_only_what_we_can_do_is_offered(
    reason: str, allowed: tuple[str, ...], cash: bool, expected: list[str]
) -> None:
    assert messages.offers(reason, allowed, cash=cash) == expected


@pytest.mark.parametrize("language", ["en", "hi", "hinglish", "ta"])
def test_the_options_are_numbered_in_every_language(language: str) -> None:
    text = messages.first(language, brand="Plum", reason_code="", options=ALL)
    lines = [line for line in text.splitlines() if re.match(r"\d\. ", line)]
    assert [line[0] for line in lines] == list("12345") and not promises(text)
    for line in lines:
        assert re.search(SCRIPT.get(language, "[a-z]"), line)
    assert "1. " not in messages.first(language, brand="Plum", reason_code="")


async def test_a_new_chat_opens_with_the_courier_s_remark() -> None:
    async with _runtime(FakeTms()) as runtime:
        ndr = {**_ndr("en"), "courier_remark": "Address incomplete, house number missing"}
        _, opening = await runtime.start("k", ndr)
        assert "the house number is missing from your address" in opening[0]
        assert "Correct the address" in opening[0] and "landmark" not in opening[0]


def test_a_landmark_is_offered_only_when_it_helps() -> None:
    def offered(remark: str) -> list[str]:
        return messages.offers("ADDRESS_ISSUE", ALL, cash=True, remark=remark)

    assert offered("Address incomplete, house number missing") == ["address", "reschedule"]
    assert offered("Pincode mismatch") == ["address", "reschedule"]
    assert offered("Could not locate, landmark needed")[0] == "landmark"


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
        ("firse delivery", "hinglish"),
        ("ha kr do", "hinglish"),
        ("must delivered between 10-12", "en"),
        ("which days are possible?", "en"),
        ("deliver on Monday morning", "en"),
        ("Monday morning", None),
    ],
)
def test_the_language_a_text_is_in(text: str, language: str | None) -> None:
    assert messages.written_in(text) == language


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hindi", True),
        ("please reply in english", True),
        ("angrezi me batao", True),
        ("தமிழில் பேசுங்கள்", True),
        ("अंग्रेजी में बताइए", True),
        ("kal subah bhej do", False),
        ("कल भेज दो", False),
    ],
)
def test_a_customer_names_a_language(text: str, expected: bool) -> None:
    assert messages.names_a_language(text) is expected


async def test_we_stay_in_their_language_whatever_they_write() -> None:
    # Even an answer that drifts to Hinglish does not change it.
    async with _runtime(FakeTms(), AIMessage("Kaunsa din theek hai?")) as runtime:
        chat, _ = await runtime.start("k", _ndr("en"))
        await runtime.reply(chat.id, "kal ghar pe nahi hoon")
        assert (await runtime.conversations.get(chat.id)).language == "en"
        assert await runtime.reply(chat.id, "STOP") == [messages.GOODBYE["en"]]


async def test_a_failed_turn_is_explained_in_their_language() -> None:
    async with _runtime(FakeTms(), *[ValueError("model down")] * 9) as runtime:
        chat, _ = await runtime.start("k", _ndr("hi"))
        assert await runtime.reply(chat.id, "नमस्ते") == [messages.UNAVAILABLE["hi"]]
        assert (await runtime.conversations.get(chat.id)).status == "human"


async def test_another_language_is_used_once_they_ask_for_it() -> None:
    model = _model(AIMessage("எந்த நாள்?"), AIMessage("Which day?"), AIMessage("Which slot?"))
    async with open_runtime(
        model=model, store=InMemoryStore(), transport=FakeTms().transport(), env={}
    ) as runtime:
        chat, _ = await runtime.start("k", _ndr("ta"))
        await runtime.reply(chat.id, "Please deliver it tomorrow")
        assert "Answer in Tamil, in Tamil script, whatever" in model.seen[-1][-1].text
        await runtime.reply(chat.id, "reply in English")
        await runtime.reply(chat.id, "நாளை")
        assert "Answer in English, whatever" in model.seen[-1][-1].text
        assert await runtime.reply(chat.id, "STOP") == [messages.GOODBYE["en"]]


async def test_a_customer_with_no_language_on_record_is_followed_until_they_ask() -> None:
    model = _model(
        AIMessage("Aapka pata kya hai?"), AIMessage("ठीक है, कौन सा दिन?"), AIMessage("ठीक है")
    )
    async with open_runtime(
        model=model, store=InMemoryStore(), transport=FakeTms().transport(), env={}
    ) as runtime:
        chat, first = await runtime.start("k", _ndr(None))
        assert first[0].startswith("Hello")

        async def language() -> str:
            return (await runtime.conversations.get(chat.id)).language

        await runtime.reply(chat.id, "pta glt h")  # no word list knows this; the model does
        assert "Judge the language" in model.seen[-1][-1].text and await language() == "hinglish"
        await runtime.reply(chat.id, "Hindi me likho")
        assert await language() == "hi"
        await runtime.reply(chat.id, "please deliver it tomorrow")
        assert "Answer in Hindi" in model.seen[-1][-1].text and await language() == "hi"


async def test_our_own_messages_follow_a_customer_with_no_language_on_record() -> None:
    async with _runtime(FakeTms(), *[ValueError("model down")] * 9) as runtime:
        chat, _ = await runtime.start("k", _ndr(None))
        assert await runtime.reply(chat.id, "नमस्ते") == [messages.UNAVAILABLE["hi"]]
