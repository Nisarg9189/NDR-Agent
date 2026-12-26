"""The TMS allows 30 requests a minute: none are wasted, and customers go before reminders."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langgraph.store.memory import InMemoryStore

from ndr_agent.adapters.tms import LIVE_RESERVE
from ndr_agent.rescue import REMIND
from ndr_agent.runtime import Runtime, open_runtime
from tests.fake_tms import FakeTms
from tests.unit.test_api import _call, _model, _read_back, _tomorrow

SHIPMENT = "/v1/shipments/DLV0001"


async def _chat(runtime: Runtime, key: str) -> str:
    ndr = await runtime.rescue_for(key)[1].ndr("DLV0001")
    return (await runtime.start(key, ndr))[0].id


def _runtime(tms: FakeTms, *script: Any) -> Any:
    env = {"NDR_PHONE_SECRET": "s"}
    return open_runtime(
        model=_model(*script), store=InMemoryStore(), transport=tms.transport(), env=env
    )


def _booking() -> tuple[Any, ...]:
    return (
        AIMessage(_read_back()),
        _call("reschedule", date_iso=_tomorrow(), slot="morning"),
        AIMessage("Booked."),
    )


async def test_a_rescue_takes_three_requests() -> None:
    tms = FakeTms()
    async with _runtime(tms, *_booking()) as runtime:
        chat = await _chat(runtime, "budget-1")
        tms.calls.clear()
        for text in ("tomorrow morning", "yes"):
            await runtime.reply(chat, text)
    assert tms.calls == [("GET", SHIPMENT), ("POST", f"{SHIPMENT}/reattempt"), ("GET", SHIPMENT)]


@pytest.mark.parametrize(("fault", "writes"), [("lost", 1), ("500", 2), ("timeout", 2)])
async def test_the_saved_check_does_not_hide_a_lost_response(fault: str, writes: int) -> None:
    """The shipment read before the write is used once: after a failure it is read again."""
    tms = FakeTms()
    async with _runtime(tms, *_booking()) as runtime:
        chat = await _chat(runtime, f"budget-{fault}")
        await runtime.reply(chat, "tomorrow morning")
        tms.fail_next("POST", fault)
        assert await runtime.reply(chat, "yes") == ["Booked."]
    assert len(tms.writes()) == writes
    events = [entry["event"] for entry in tms.shipments["DLV0001"]["timeline"]]
    assert events.count("REATTEMPT_SCHEDULED") == 1


async def test_the_order_is_read_again_after_a_change() -> None:
    tms = FakeTms()
    async with _runtime(tms, *_booking(), AIMessage("Anything else?")) as runtime:
        chat = await _chat(runtime, "budget-2")
        for text in ("tomorrow morning", "yes"):
            await runtime.reply(chat, text)
        tms.calls.clear()
        await runtime.reply(chat, "thanks")
    assert tms.calls == [("GET", "/v1/ndr")]


async def test_a_waiting_reminder_does_not_hold_up_the_customer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _runtime(FakeTms(), AIMessage("Which day?")) as runtime:
        chat = await _chat(runtime, "budget-3")
        tms = runtime.rescue_for("budget-3")[1]
        turn, asked, read = asyncio.Event(), asyncio.Event(), tms.shipment

        async def slow(awb: str, *, reserve: int = 0) -> dict[str, Any]:
            assert reserve == LIVE_RESERVE
            asked.set()
            await turn.wait()  # the rate limit
            return await read(awb)

        monkeypatch.setattr(tms, "shipment", slow)
        reminder = asyncio.create_task(runtime.rescue_for("budget-3")[0].due(chat, REMIND))
        await asked.wait()
        assert await asyncio.wait_for(runtime.reply(chat, "hello"), 5) == ["Which day?"]
        turn.set()
        await reminder
        said = [m.text for m in await runtime.conversations.messages(chat)]
        assert said[1:] == ["hello", "Which day?"]  # and no reminder on top of it
