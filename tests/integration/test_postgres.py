"""Against a real Postgres: set NDR_TEST_DATABASE_URL, for example to docker-compose's.

docker compose up -d --wait
NDR_TEST_DATABASE_URL=postgresql://ndr:ndr@127.0.0.1:5439/ndr uv run pytest tests/integration
"""

from __future__ import annotations

import asyncio
import os
import uuid

import pytest

from ndr_agent.runtime import open_runtime
from tests.fake_tms import FakeTms
from tests.unit.test_api import _model

URL = os.environ.get("NDR_TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not URL, reason="NDR_TEST_DATABASE_URL is not set")


async def test_opt_out_history_and_reminders_survive_a_restart() -> None:
    tms = FakeTms()
    env = {"DATABASE_URL": URL, "NDR_PHONE_SECRET": "test", "NDR_TMS_KEY": "k"}
    phone = f"9{uuid.uuid4().int % 10**9:09d}"  # a new customer on every run
    ndr = {"awb": "DLV0001", "brand": "Plum", "customer": {"phone": phone}}

    async with open_runtime(model=_model(), transport=tms.transport(), env=env) as first:
        conversation, sent = await first.start("k", ndr)
        other, _ = await first.start("k", ndr)
    async with open_runtime(model=_model(), transport=tms.transport(), env=env) as second:
        assert second.waker.pending() >= 2  # both reminders are back
        assert [m.text for m in await second.conversations.messages(conversation.id)] == sent
        assert await second.reply(conversation.id, "STOP")
    async with open_runtime(model=_model(), transport=tms.transport(), env=env) as third:
        assert await third.conversations.is_opted_out(other.id)  # the person, not one chat
        assert await third.reply(other.id, "hello?") == []
        _, sent_again = await third.start("k", ndr)
        assert sent_again == []
    assert tms.shipments["DLV0001"]["opted_out"]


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
