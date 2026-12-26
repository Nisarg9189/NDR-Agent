"""The same thing arriving twice: a start, a customer message, a failed delivery."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from ndr_agent.adapters.conversations import CONVERSATIONS
from ndr_agent.console import _summary
from ndr_agent.rescue import PENDING
from ndr_agent.runtime import Runtime, open_runtime
from tests.fake_tms import FakeTms
from tests.unit.test_api import _app, _call, _model, _read_back, _say, _start, _tomorrow

NDR = {
    "ndr_id": "N1",
    "awb": "DLV0001",
    "brand": "Plum",
    "reason_code": "ADDRESS_ISSUE",
    "customer": {"phone": "9000000001"},
}
AGAIN = {**NDR, "ndr_id": "N2", "reason_code": "COD_NOT_READY"}


@asynccontextmanager
async def _runtime(tms: FakeTms, *script: Any) -> AsyncIterator[Runtime]:
    async with open_runtime(model=_model(*script), transport=tms.transport(), env={}) as runtime:
        yield runtime


async def test_a_start_sent_again_gives_the_same_chat() -> None:
    async with _runtime(FakeTms()) as runtime:
        both = await asyncio.gather(runtime.start("k", NDR), runtime.start("k", NDR))
        assert both[0][0].id == both[1][0].id and both[0][1] == both[1][1]
        assert len(await runtime.conversations.messages(both[0][0].id)) == 1


async def test_a_new_start_after_an_answer_closes_the_old_chat() -> None:
    async with _runtime(FakeTms(), AIMessage("Which day?")) as runtime:
        old, _ = await runtime.start("k", NDR)
        await runtime.reply(old.id, "hello")
        new, first = await runtime.start("k", NDR)
        assert new.id != old.id and len(first) == 1
        assert (await runtime.conversations.get(old.id)).status == "closed"
        assert await runtime.reply(old.id, "kal") == []


async def test_a_second_failure_leaves_one_active_chat_and_one_reminder() -> None:
    async with _runtime(FakeTms()) as runtime:
        old, _ = await runtime.start("k", NDR, key="N1")
        new, first = await runtime.start("k", AGAIN, key="N2")
        assert new.id != old.id and "cash" in first[0]
        assert [c.status for c in await runtime.conversations.all()] == ["closed", "open"]
        assert await runtime.store.aget(PENDING, old.id) is None
        assert await runtime.store.aget(PENDING, new.id) is not None
        # The feed repeating the first failure does not bring its chat back.
        assert (await runtime.start("k", NDR, key="N1"))[0].status == "closed"
        assert (await runtime.conversations.get(new.id)).status == "open"


async def test_a_second_failure_stays_with_the_person_who_took_over() -> None:
    async with _runtime(FakeTms()) as runtime:
        old, _ = await runtime.start("k", NDR, key="N1")
        await runtime.take_over(old.id)
        assert (await runtime.start("k", AGAIN, key="N2"))[0].id == old.id
        assert len(await runtime.store.asearch(CONVERSATIONS)) == 1


async def test_a_booking_counts_only_for_the_chat_that_made_it() -> None:
    script = [
        AIMessage(_read_back()),
        _call("reschedule", date_iso=_tomorrow(), slot="morning"),
        AIMessage("Booked."),
    ]
    async with _runtime(FakeTms(), *script) as runtime:
        old, _ = await runtime.start("k", NDR, key="N1")
        new, _ = await runtime.start("k", AGAIN, key="N2")
        for text in ("kal subah", "haan"):
            await runtime.reply(new.id, text)
        rows = [
            (await _summary(runtime, await runtime.conversations.get(i)))[0]
            for i in (old.id, new.id)
        ]
        assert [row.outcome for row in rows] == [None, "booked"]


async def test_the_same_message_twice_at_once_is_answered_once() -> None:
    async with _runtime(FakeTms(), AIMessage("Which day?")) as runtime:
        chat, _ = await runtime.start("k", NDR)
        answers = await asyncio.gather(*(runtime.reply(chat.id, "hello") for _ in range(3)))
        assert answers == [["Which day?"]] * 3
        assert len(await runtime.conversations.messages(chat.id)) == 3


async def test_yes_to_two_questions_in_a_row_is_two_answers() -> None:
    async with _runtime(FakeTms(), AIMessage("Is it 5pm?"), AIMessage("At home?")) as runtime:
        chat, _ = await runtime.start("k", NDR)
        assert await runtime.reply(chat.id, "yes") == ["Is it 5pm?"]
        assert await runtime.reply(chat.id, "yes") == ["At home?"]


async def test_a_caller_that_gives_up_does_not_stop_the_answer() -> None:
    async with _runtime(FakeTms(), AIMessage("Which day?")) as runtime:
        chat, _ = await runtime.start("k", NDR)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(runtime.reply(chat.id, "hello"), 0)
        first = asyncio.create_task(runtime.reply(chat.id, "hello"))
        await asyncio.sleep(0)
        first.cancel()
        assert await runtime.reply(chat.id, "hello") == ["Which day?"]


def test_a_message_with_an_id_is_answered_once_however_late_it_comes_back() -> None:
    model = _model(AIMessage("Which day?"), AIMessage("Morning?"))
    with _app(model, FakeTms()) as client:
        chat = _start(client)["conversation_id"]
        path, sent = f"/api/eval/conversations/{chat}/messages", {"text": "hello"}
        first = client.post(path, json=sent, headers={"Idempotency-Key": "m1"}).json()
        assert _say(client, chat, "kal") == ["Morning?"]
        assert client.post(path, json=sent, headers={"Idempotency-Key": "m1"}).json() == first
