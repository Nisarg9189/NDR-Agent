"""Against a real Postgres: set NDR_TEST_DATABASE_URL, for example to docker-compose's.

docker compose up -d --wait
docker compose exec db createdb -U ndr ndr_test
NDR_TEST_DATABASE_URL=postgresql://ndr:ndr@127.0.0.1:5439/ndr_test uv run pytest tests/integration

Use a database of its own: these tests leave conversations behind, which would show in the console.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from ndr_agent.runtime import open_runtime
from tests.fake_tms import FakeTms
from tests.unit.test_api import _call, _model, _tomorrow

URL = os.environ.get("NDR_TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not URL, reason="NDR_TEST_DATABASE_URL is not set")


def _shipment(phone: str) -> tuple[FakeTms, dict[str, Any]]:
    """A shipment of its own: the database keeps the ones of earlier runs."""
    tms, awb = FakeTms(), f"DLV{phone}"
    tms.shipments[awb] = {**tms.shipments.pop("DLV0001"), "awb": awb}
    tms.awbs = [awb]
    return tms, {"awb": awb, "brand": "Plum", "customer": {"phone": phone}}


async def test_opt_out_history_and_reminders_survive_a_restart() -> None:
    env = {"DATABASE_URL": URL, "NDR_PHONE_SECRET": "test", "NDR_TMS_KEY": "k"}
    phone = f"9{uuid.uuid4().int % 10**9:09d}"  # a new customer on every run
    tms, ndr = _shipment(phone)
    awb = ndr["awb"]

    async with open_runtime(model=_model(), transport=tms.transport(), env=env) as first:
        conversation, sent = await first.start("k", ndr)
        other, _ = await first.start("k", {**ndr, "awb": f"{awb}-2"})
    async with open_runtime(model=_model(), transport=tms.transport(), env=env) as second:
        assert second.waker.pending() >= 2  # both reminders are back
        assert [m.text for m in await second.conversations.messages(conversation.id)] == sent
        assert await second.reply(conversation.id, "STOP")
    async with open_runtime(model=_model(), transport=tms.transport(), env=env) as third:
        assert await third.conversations.is_opted_out(other.id)  # the person, not one chat
        assert await third.reply(other.id, "hello?") == []
        _, sent_again = await third.start("k", ndr)
        assert sent_again == []
    assert tms.shipments[awb]["opted_out"]


async def test_the_agent_s_history_survives_a_restart() -> None:
    env = {"DATABASE_URL": URL, "NDR_PHONE_SECRET": "test", "NDR_TMS_KEY": "k"}
    phone = f"9{uuid.uuid4().int % 10**9:09d}"
    tms, ndr = _shipment(phone)
    model = _model(
        AIMessage("Tomorrow morning?"),
        _call("reschedule", date_iso=_tomorrow(), slot="morning"),
        AIMessage("Booked."),
    )
    async with open_runtime(model=model, transport=tms.transport(), env=env) as first:
        conversation, _ = await first.start("k", ndr)
        for text in ("tomorrow morning", "yes"):
            await first.reply(conversation.id, text)
    model = _model(AIMessage("Yes, booked."))
    async with open_runtime(model=model, transport=tms.transport(), env=env) as second:
        assert await second.reply(conversation.id, "done?") == ["Yes, booked."]
    assert any(m.type == "tool" and m.text.startswith("DONE") for m in model.seen[-1])


async def test_many_messages_at_once_keep_their_order_and_pages() -> None:
    env = {"DATABASE_URL": URL, "NDR_PHONE_SECRET": "test"}
    async with open_runtime(model=_model(), env=env) as runtime:
        store = runtime.conversations
        conversations = [await store.start(awb=f"A{i}", phone="9000000001") for i in range(20)]
        await asyncio.gather(*(store.add(c.id, "customer", "hi") for c in conversations * 5))
        for conversation in conversations:
            assert [m.seq for m in await store.messages(conversation.id)] == [1, 2, 3, 4, 5]
        first = conversations[0].id
        for _ in range(600):  # more than one page of the store's search
            await store.add(first, "customer", "x")
        assert [m.seq for m in await store.messages(first)] == list(range(1, 606))


async def test_the_pool_reconnects_after_the_database_drops_it() -> None:
    import psycopg

    env = {"DATABASE_URL": URL, "NDR_PHONE_SECRET": "test"}
    async with open_runtime(model=_model(), env=env) as runtime:
        conversation = await runtime.conversations.start(awb="A", phone="9000000001")
        async with await psycopg.AsyncConnection.connect(URL, autocommit=True) as admin:
            await admin.execute(
                "select pg_terminate_backend(pid) from pg_stat_activity "
                "where datname = current_database() and pid <> pg_backend_pid()"
            )
        assert (await runtime.conversations.get(conversation.id)).awb == "A"
