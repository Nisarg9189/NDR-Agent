"""A customer who goes silent is reminded once and then passed to the team, whenever they stop."""

from __future__ import annotations

from contextlib import AbstractAsyncContextManager
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langgraph.store.memory import InMemoryStore

from ndr_agent.adapters.waker import REMINDERS
from ndr_agent.changes import TeamChange
from ndr_agent.harness.protocols import WakeTarget
from ndr_agent.messages import reminder
from ndr_agent.rescue import HAND_OVER, REMIND
from ndr_agent.runtime import Runtime, open_runtime
from tests.fake_tms import FakeTms
from tests.unit.test_api import _call, _model, _read_back, _tomorrow

ENV = {"NDR_PHONE_SECRET": "s", "NDR_TMS_KEY": "k"}


def _open(
    *script: Any, tms: FakeTms | None = None, store: InMemoryStore | None = None
) -> AbstractAsyncContextManager[Runtime]:
    transport = (tms or FakeTms()).transport()
    return open_runtime(
        model=_model(*script), store=store or InMemoryStore(), transport=transport, env=ENV
    )


async def _start(runtime: Runtime) -> str:
    ndr = await runtime.rescue_for("k")[1].ndr("DLV0001")
    return (await runtime.start("k", ndr))[0].id


async def _timers(runtime: Runtime) -> list[str]:
    """What is waiting to happen, as saved."""
    return [item.value["message"] for item in await runtime.store.asearch(REMINDERS)]


async def _hour_passes(runtime: Runtime, chat: str) -> None:
    """The saved timer goes off."""
    (item,) = await runtime.store.asearch(REMINDERS)
    await runtime.waker.cancel(item.key)
    await runtime._deliver(WakeTarget(chat), item.value["message"])


async def test_a_customer_who_stops_halfway_is_reminded_once_and_then_handed_over() -> None:
    async with _open(AIMessage("Which day suits you?"), AIMessage("Take your time.")) as runtime:
        chat = await _start(runtime)
        await runtime.reply(chat, "wait, I will tell you")
        assert await _timers(runtime) == [REMIND]
        await _hour_passes(runtime, chat)
        said = [m.text for m in await runtime.conversations.messages(chat)]
        assert said[-1] == reminder("en", brand="Plum")
        assert await _timers(runtime) == [HAND_OVER]
        await runtime.reply(chat, "one minute")  # answers it, then goes silent again
        assert await _timers(runtime) == [HAND_OVER]
        await _hour_passes(runtime, chat)
        said = [m.text for m in await runtime.conversations.messages(chat)]
        assert said.count(reminder("en", brand="Plum")) == 1
        assert (await runtime.conversations.get(chat)).status == "human"
        assert await _timers(runtime) == []


async def test_no_reminder_once_the_delivery_is_booked() -> None:
    script = (
        AIMessage(_read_back()),
        _call("reschedule", date_iso=_tomorrow(), slot="morning"),
        AIMessage("Booked."),
        AIMessage("You are welcome."),
    )
    async with _open(*script) as runtime:
        chat = await _start(runtime)
        await runtime.reply(chat, "tomorrow morning")
        assert await _timers(runtime) == [REMIND]
        for text in ("yes", "thanks"):
            await runtime.reply(chat, text)
            assert await _timers(runtime) == []


@pytest.mark.parametrize(
    "script",
    [
        (_call("hand_to_ops", message="A team member will help.", why="asked"), AIMessage("ok")),
        (ValueError("the model is down"),),
    ],
)
async def test_no_reminder_once_the_team_has_the_chat(script: tuple[Any, ...]) -> None:
    async with _open(*script) as runtime:
        chat = await _start(runtime)
        await runtime.reply(chat, "I want a person")
        assert (await runtime.conversations.get(chat)).status == "human"
        assert await _timers(runtime) == []


async def test_no_reminder_after_an_angry_message_until_they_write_again() -> None:
    script = (_call("customer_upset"), AIMessage("Sorry."), AIMessage("Which slot?"))
    async with _open(*script) as runtime:
        chat = await _start(runtime)
        await runtime.reply(chat, "useless idiots")
        assert (await runtime.conversations.get(chat)).status == "open"
        assert await _timers(runtime) == []
        await runtime.reply(chat, "fine, send it tomorrow")
        assert await _timers(runtime) == [REMIND]


async def test_no_reminder_after_stop() -> None:
    async with _open(AIMessage("Which day?")) as runtime:
        chat = await _start(runtime)
        for text in ("hello", "STOP"):
            await runtime.reply(chat, text)
        assert await _timers(runtime) == []


async def test_a_restart_keeps_the_timer_of_a_half_finished_chat() -> None:
    store = InMemoryStore()
    async with _open(AIMessage("Which day?"), store=store) as runtime:
        chat = await _start(runtime)
        await runtime.reply(chat, "hello")
    async with _open(store=store) as runtime:
        assert runtime.waker.pending() == 1 and await _timers(runtime) == [REMIND]


async def test_a_chat_given_back_to_the_agent_gets_its_reminder_only_if_nothing_is_saved() -> None:
    async with _open() as runtime:  # no script: the agent has nothing to answer
        chat = await _start(runtime)
        await runtime.take_over(chat)
        assert await _timers(runtime) == []
        await runtime.hand_back(chat)
        assert await _timers(runtime) == [REMIND]
        await runtime.take_over(chat)
        change = TeamChange(action="reschedule", date=_tomorrow(), slot="evening")
        assert (await runtime.change(chat, change)).startswith("DONE")
        await runtime.hand_back(chat)
        assert await _timers(runtime) == []
