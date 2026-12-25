"""The console's live demo: poll, scripted customers and reset, beside real chats."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.store.memory import InMemoryStore

from ndr_agent.adapters.waker import REMINDERS
from ndr_agent.api import create_app
from ndr_agent.runtime import Runtime, open_runtime
from tests.fake_tms import FakeTms
from tests.team import set_sign_in, sign_in
from tests.unit.test_api import Scripted, _call, _tomorrow


class ManyCustomers(FakeTms):
    """Each order has a customer of its own."""

    def _list(self, params: httpx.QueryParams) -> httpx.Response:
        body = super()._list(params).json()
        for ndr in body["data"]:
            ndr["customer"]["phone"] = f"90000{int(ndr['awb'][3:]):05d}"
        return httpx.Response(200, json=body)


class Agent(Scripted):
    """Asks, and books on the customer's second message; the same for any number of chats."""

    def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> ChatResult:
        answer = AIMessage("Tomorrow morning?")
        if messages[-1].type == "tool":
            answer = AIMessage("Booked.")
        elif any(m.type == "ai" and "Tomorrow morning?" in m.text for m in messages):
            answer = _call("reschedule", date_iso=_tomorrow(), slot="morning")
        return ChatResult(generations=[ChatGeneration(message=answer)])


def _runtime(tms: FakeTms, key: str, store: InMemoryStore | None = None) -> Any:
    return open_runtime(
        model=Agent(messages=iter([]), script=[]),
        store=store or InMemoryStore(),
        transport=tms.transport(),
        env={"NDR_PHONE_SECRET": "s", "NDR_TMS_KEY": key, "NDR_LEARNING": "1"},
    )


async def _until(check: Any) -> None:
    for _ in range(2000):
        if check():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("it never happened")


async def _polled(runtime: Runtime) -> None:
    runtime.demo.poll()
    await _until(lambda: runtime.demo.status.next_poll_at)


async def test_polling_messages_each_delivery_once_and_sets_no_reminders() -> None:
    tms = ManyCustomers(60)
    async with _runtime(tms, "demo-1") as runtime:
        runtime.demo.poll()
        runtime.demo.poll()  # a second person presses it too
        await _until(lambda: runtime.demo.status.next_poll_at)
        status = runtime.demo.status
        assert (status.found, status.started, status.already) == (60, 60, 0)
        await runtime.demo.stop()
        await _polled(runtime)
        assert (runtime.demo.status.started, runtime.demo.status.already) == (0, 60)
        chats = await runtime.conversations.all()
        assert len(chats) == 60 and all(c.demo for c in chats)
        for chat in chats:
            assert len(await runtime.conversations.messages(chat.id)) == 1
        assert await runtime.store.asearch(REMINDERS) == []
    assert tms.writes() == []


async def test_polling_leaves_a_chat_someone_else_started_alone() -> None:
    async with _runtime(ManyCustomers(2), "demo-2") as runtime:
        ndr = await runtime.rescue_for("judge")[1].ndr("DLV0001")
        chat, _ = await runtime.start("judge", ndr)
        await runtime.reply(chat.id, "hello")
        await _polled(runtime)
        assert (await runtime.conversations.get(chat.id)).status == "open"
        assert (runtime.demo.status.started, runtime.demo.status.already) == (1, 1)


async def test_a_real_start_replaces_an_unanswered_demo_chat() -> None:
    async with _runtime(ManyCustomers(1), "demo-3") as runtime:
        await _polled(runtime)
        (demo,) = await runtime.conversations.all()
        ndr = await runtime.rescue_for("judge")[1].ndr("DLV0001")
        chat, said = await runtime.start("judge", ndr)
        assert chat.id != demo.id and not chat.demo and len(said) == 1
        assert len(await runtime.store.asearch(REMINDERS)) == 1


async def test_scripted_customers_change_the_tms_and_reset_removes_only_the_demo() -> None:
    tms, store = ManyCustomers(25), InMemoryStore()
    async with _runtime(tms, "demo-4", store) as runtime:
        real, _ = await runtime.start("k4", await runtime.rescue_for("k4")[1].ndr("DLV0025"))
        await _polled(runtime)
        # Its own limiter: twenty customers would wait for the real one's minute.
        runtime.rescue_for("demo-4")[1]._limiter = runtime.rescue_for("free")[1]._limiter
        runtime.rescue_for("free")[1]._limiter._limit = 1000
        runtime.demo.play()
        await _until(lambda: runtime.demo.status.played == 20)
        booked = [a for a, s in tms.shipments.items() if s["next_attempt"]]
        assert len(booked) == len(tms.writes()) == 20 and "DLV0025" not in booked
        chats = await runtime.conversations.all()
        assert sum(c.scripted for c in chats) == 20
        assert await runtime.store.asearch(REMINDERS, limit=50) != []  # the real chat's
        opted_out = next(c for c in chats if c.demo and not c.scripted)
        await runtime.reply(opted_out.id, "STOP")

        runtime.demo.reset()
        await _until(lambda: not runtime.demo.status.resetting)
        assert [c.id for c in await runtime.conversations.all()] == [real.id]
        left = {(item.namespace, item.key) for item in await store.asearch((), limit=5000)}
        gone = {c.id for c in chats if c.demo} | {c.awb for c in chats if c.demo}
        assert [e for e in left if any(g in str(e) for g in gone)] == []
        assert runtime.demo.status.polling is False and len(tms.writes()) == 21

        await _polled(runtime)  # starts again, but never for the one who said STOP
        again = [c for c in await runtime.conversations.all() if c.awb == opted_out.awb]
        assert await runtime.conversations.messages(again[0].id) == []


def test_the_console_counts_the_demo_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    set_sign_in(monkeypatch)
    monkeypatch.setenv("NDR_TMS_KEY", "demo-5")
    monkeypatch.setenv("NDR_PHONE_SECRET", "s")
    app = create_app(
        model=Agent(messages=iter([]), script=[]),
        transport=ManyCustomers(3).transport(),
        store=InMemoryStore(),
        eval_hooks=True,
    )
    with TestClient(app) as client:
        assert client.post("/api/ops/live-demo/poll").status_code == 401
        client.headers.update(sign_in(client))
        body = {"awb": "DLV0001", "tms_api_key": "judge"}
        client.post("/api/eval/conversations", json=body)
        assert client.post("/api/ops/live-demo/poll").status_code == 202
        for _ in range(500):
            inbox = client.get("/api/ops/conversations").json()
            if inbox["demo"]["next_poll_at"]:
                break
        assert (inbox["metrics"]["contacted"], inbox["demo"]["contacted"]) == (1, 2)
        row = next(r for r in inbox["conversations"] if r["demo"])
        for text in ("morning", "yes"):
            client.post(f"/api/chat/{row['id']}/messages", json={"text": text})
        inbox = client.get("/api/ops/conversations").json()
        assert (inbox["demo"]["replied"], inbox["demo"]["saved"]) == (1, 1)
        assert inbox["metrics"]["resolved"] == 0
        assert next(r for r in inbox["conversations"] if r["id"] == row["id"])["state"] == "booked"


async def test_a_reset_does_not_wait_for_customers_who_are_queuing() -> None:
    async with _runtime(ManyCustomers(5), "demo-6") as runtime:
        await _polled(runtime)
        limiter = runtime.rescue_for("demo-6")[1]._limiter
        limiter.pause(60)  # the TMS said to wait a minute
        runtime.demo.play()
        await _until(lambda: runtime.demo.status.to_play == 5)
        runtime.demo.reset()
        await asyncio.wait_for(_until(lambda: not runtime.demo.status.resetting), 5)
        assert await runtime.conversations.all() == []
        assert not runtime.demo.status.playing


async def test_new_chat_works_after_the_demo_messaged_everyone() -> None:
    async with _runtime(ManyCustomers(2), "demo-new") as runtime:
        await _polled(runtime)
        answered, untouched = await runtime.conversations.all()
        await runtime.conversations.add(answered.id, "customer", "hello")
        fresh = await runtime.start_next("demo-new")
        assert fresh and fresh.awb == untouched.awb and not fresh.demo
        assert len(await runtime.conversations.messages(fresh.id)) == 1
        assert len(await runtime.store.asearch(REMINDERS)) == 1
        assert {c.id for c in await runtime.conversations.all()} == {answered.id, fresh.id}
        # An answered demo chat and a real one are never taken.
        assert await runtime.start_next("demo-new") is None
