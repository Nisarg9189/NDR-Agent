"""Changes the TMS could not save: kept, tried again, and given up when they should be."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage
from langgraph.store.memory import InMemoryStore

from ndr_agent import later
from ndr_agent.adapters.tms import RateLimiter
from ndr_agent.changes import TeamChange
from ndr_agent.console import _summary
from ndr_agent.later import KEEP_TRYING, SAVE, UNSAVED
from ndr_agent.runtime import Runtime, open_runtime
from tests.fake_tms import FakeTms
from tests.unit.test_api import _call, _model, _read_back, _tomorrow

NDR = {
    "ndr_id": "N1",
    "awb": "DLV0001",
    "brand": "Plum",
    "reason_code": "CUSTOMER_REFUSED",
    "customer": {"phone": "9000000001", "preferred_language": "en"},
}
ASK, RETURN, WAIT = (
    AIMessage("Shall we return it?"),
    _call("confirm_return", reason="not wanted"),
    AIMessage("It is not saved yet. Our team will confirm it."),
)
BOOK = _call("reschedule", date_iso=_tomorrow(), slot="morning")


class DownTms(FakeTms):
    """Reads work and every write answers 500, as the sandbox did on 26 December 2026."""

    down = True

    def _handle(self, request: httpx.Request) -> httpx.Response:
        if self.down and request.method == "POST":
            self.calls.append(("FAILED", request.url.path))
            return httpx.Response(500, json={"error": {"code": "INTERNAL"}})
        return super()._handle(request)


async def _no_wait(_seconds: float) -> None:
    return None


@asynccontextmanager
async def _runtime(
    tms: FakeTms, *script: Any, store: Any = None, env: dict[str, str] | None = None
) -> AsyncIterator[Runtime]:
    async with open_runtime(
        model=_model(*script),
        transport=tms.transport(),
        store=store or InMemoryStore(),
        env=env or {},
    ) as runtime:
        tms_client = runtime.rescue_for("k")[1]
        tms_client._sleep = _no_wait
        tms_client._limiter = RateLimiter(1000)  # the real one would wait for its minute
        yield runtime


async def _unsaved_return(runtime: Runtime) -> str:
    chat, _ = await runtime.start("k", NDR)
    await runtime.reply(chat.id, "send it back")
    await runtime.reply(chat.id, "yes")
    assert await _waiting(runtime, chat.id) == ["return"]
    return chat.id


async def _waiting(runtime: Runtime, chat: str) -> list[str]:
    item = await runtime.store.aget(UNSAVED, chat)
    return [plan["action"] for plan in item.value["plans"]] if item else []


async def _again(runtime: Runtime, chat: str) -> None:
    await runtime.rescue_for("k")[0].due(chat, SAVE)


async def _state(runtime: Runtime, chat: str) -> tuple[str, str]:
    row, _, _ = await _summary(runtime, await runtime.conversations.get(chat))
    return row.state, row.handoff


async def _said(runtime: Runtime, chat: str) -> list[str]:
    return [m.text for m in await runtime.conversations.messages(chat)]


async def test_a_return_is_saved_once_the_tms_works_and_the_customer_is_told() -> None:
    tms = DownTms()
    async with _runtime(tms, ASK, RETURN, WAIT) as runtime:
        chat = await _unsaved_return(runtime)
        assert await _state(runtime, chat) == ("needs_person", "saving again")
        before = await _said(runtime, chat)
        await _again(runtime, chat)  # still down: tried once, nobody is told
        assert await _waiting(runtime, chat) == ["return"]
        assert await _said(runtime, chat) == before
        tms.down = False
        await _again(runtime, chat)
        assert tms.writes() == ["/v1/shipments/DLV0001/rto"]
        said = await _said(runtime, chat)
        assert len(said) == len(before) + 1 and "return" in said[-1]
        assert await _state(runtime, chat) == ("returned", "")
        assert "will be returned" in (await runtime.conversations.get(chat)).team_did
        await _again(runtime, chat)  # a timer that fires twice does nothing
        assert len(tms.writes()) == 1 and len(await _said(runtime, chat)) == len(said)


async def test_a_background_try_costs_few_requests() -> None:
    tms = DownTms()
    async with _runtime(tms, ASK, RETURN, WAIT) as runtime:
        chat = await _unsaved_return(runtime)
        tms.calls.clear()
        await _again(runtime, chat)
        assert [method for method, _ in tms.calls].count("FAILED") == 1 and len(tms.calls) <= 4


async def test_a_write_whose_answer_was_lost_is_not_made_twice() -> None:
    tms = DownTms()
    async with _runtime(tms, ASK, RETURN, WAIT) as runtime:
        chat = await _unsaved_return(runtime)
        tms.down = False
        tms.fail_next("POST", "lost")
        await _again(runtime, chat)
        assert len(tms.writes()) == 1 and await _waiting(runtime, chat) == []


async def test_the_customer_may_choose_something_else_meanwhile() -> None:
    tms = DownTms()
    read_back = AIMessage(_read_back())
    async with _runtime(tms, ASK, RETURN, WAIT, read_back, BOOK, AIMessage("Booked.")) as runtime:
        chat = await _unsaved_return(runtime)
        tms.down = False
        await runtime.reply(chat, "no wait, bring it tomorrow morning")
        await runtime.reply(chat, "yes")
        assert await _waiting(runtime, chat) == []
        await _again(runtime, chat)
        assert tms.writes() == ["/v1/shipments/DLV0001/reattempt"]
        assert await _state(runtime, chat) == ("booked", "")


async def test_the_customer_may_take_it_back() -> None:
    tms = DownTms()
    async with _runtime(
        tms, ASK, RETURN, WAIT, _call("cancel_unsaved_change"), AIMessage("Okay, kept.")
    ) as runtime:
        chat = await _unsaved_return(runtime)
        await runtime.reply(chat, "no, do not return it")
        tms.down = False
        await _again(runtime, chat)
        assert tms.writes() == [] and await _waiting(runtime, chat) == []
        assert (await _state(runtime, chat))[0] == "replied"


async def test_it_stops_once_a_person_goes_on_with_the_chat() -> None:
    tms = DownTms()
    async with _runtime(tms, ASK, RETURN, WAIT) as runtime:
        chat = await _unsaved_return(runtime)
        await runtime.take_over(chat)
        await runtime.ops_say(chat, "Would you like it tomorrow instead?")
        tms.down = False
        await _again(runtime, chat)
        assert tms.writes() == [] and await _waiting(runtime, chat) == []
        assert (await _state(runtime, chat))[0] == "needs_person"


async def test_a_change_by_the_team_is_kept_too() -> None:
    tms = DownTms()
    async with _runtime(tms) as runtime:
        chat, _ = await runtime.start("k", NDR)
        await runtime.take_over(chat.id)
        result = await runtime.change(chat.id, TeamChange(action="return"))
        assert result.startswith("NOT CONFIRMED")
        await runtime.ops_say(chat.id, "We are saving it.")
        tms.down = False
        await _again(runtime, chat.id)
        assert len(tms.writes()) == 1
        assert "will be returned" in (await runtime.conversations.get(chat.id)).team_did


async def test_an_address_waits_with_the_new_delivery() -> None:
    tms = DownTms()
    async with _runtime(tms) as runtime:
        chat, _ = await runtime.start("k", NDR)
        await runtime.take_over(chat.id)
        address = {"line1": "Flat 2, MG Road", "city": "Pune", "pincode": "411001"}
        await runtime.change(chat.id, TeamChange(action="landmark", landmark="SBI ATM"))
        await runtime.change(chat.id, TeamChange(action="address", **address))
        await runtime.change(
            chat.id, TeamChange(action="reschedule", date=_tomorrow(), slot="evening")
        )
        assert await _waiting(runtime, chat.id) == ["address", "reschedule"]
        tms.down = False
        await _again(runtime, chat.id)
        assert [path.rsplit("/")[-1] for path in tms.writes()] == ["address", "reattempt"]
        assert tms.shipments["DLV0001"]["address"]["line1"] == "Flat 2, MG Road"


async def test_a_stop_reaches_the_tms_later_and_nothing_is_sent() -> None:
    tms = DownTms()
    async with _runtime(tms) as runtime:
        chat, _ = await runtime.start("k", NDR)
        await runtime.reply(chat.id, "STOP")
        said = await _said(runtime, chat.id)
        assert await _waiting(runtime, chat.id) == ["opt_out"]
        await runtime.close(chat.id)
        tms.down = False
        await _again(runtime, chat.id)
        assert tms.shipments["DLV0001"]["opted_out"] is True
        assert await _said(runtime, chat.id) == said


async def test_a_slot_that_is_over_is_not_booked_later() -> None:
    tms = DownTms()
    async with _runtime(tms) as runtime:
        chat, _ = await runtime.start("k", NDR)
        await runtime.take_over(chat.id)
        change = TeamChange(action="reschedule", date=_tomorrow(), slot="morning")
        await runtime.change(chat.id, change)
        tms.down = False
        rescue = runtime.rescue_for("k")[0]
        rescue._changes._clock = lambda: datetime.now(UTC) + timedelta(days=5)
        await _again(runtime, chat.id)
        assert tms.writes() == [] and await _waiting(runtime, chat.id) == []
        assert await _state(runtime, chat.id) == ("needs_person", "taken over in the console")


async def test_it_gives_up_after_some_hours() -> None:
    tms = DownTms()
    async with _runtime(tms, ASK, RETURN, WAIT) as runtime:
        chat = await _unsaved_return(runtime)
        tms.down = False
        rescue = runtime.rescue_for("k")[0]
        rescue._later._clock = lambda: datetime.now(UTC) + KEEP_TRYING
        await _again(runtime, chat)
        assert tms.writes() == [] and await _waiting(runtime, chat) == []
        assert await _state(runtime, chat) == ("needs_person", "change not confirmed")


@pytest.mark.parametrize(("key", "saved"), [("k", True), ("another", False)])
async def test_it_goes_on_after_a_restart_but_only_with_the_same_key(
    key: str, saved: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    tms, store = DownTms(), InMemoryStore()
    monkeypatch.setattr(later, "WAITS", (0.002,))
    async with _runtime(tms, ASK, RETURN, WAIT, store=store) as runtime:
        chat = await _unsaved_return(runtime)
    tms.down = False
    async with _runtime(tms, store=store, env={"NDR_TMS_KEY": key}) as runtime:
        for _ in range(200):  # its own timer fires
            if not await _waiting(runtime, chat):
                break
            await asyncio.sleep(0.01)
        assert len(tms.writes()) == (1 if saved else 0)
        assert (await _state(runtime, chat))[0] == ("returned" if saved else "needs_person")
