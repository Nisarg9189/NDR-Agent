from __future__ import annotations

import asyncio

import pytest
from langgraph.store.memory import InMemoryStore

from ndr_agent.adapters.channel import StoreChannel
from ndr_agent.adapters.conversations import ConversationStore

PHONE = "+91 90000 00001"


def _make() -> tuple[ConversationStore, StoreChannel, InMemoryStore]:
    store = InMemoryStore()
    conversations = ConversationStore(store, secret=b"test-secret")
    return conversations, StoreChannel(conversations), store


async def test_sent_messages_are_read_back_in_order() -> None:
    conversations, channel, _ = _make()
    c = await conversations.start(awb="DLV1", phone=PHONE)
    assert await channel.send(c.id, "hello")
    await conversations.add(c.id, "customer", "kal subah")
    assert await channel.send(c.id, "confirmed")
    assert [(m.seq, m.sender, m.text) for m in await conversations.messages(c.id)] == [
        (1, "agent", "hello"),
        (2, "customer", "kal subah"),
        (3, "agent", "confirmed"),
    ]
    assert [m.text for m in await conversations.messages(c.id, after=2)] == ["confirmed"]


async def test_messages_sent_at_the_same_moment_are_all_kept() -> None:
    conversations, channel, _ = _make()
    c = await conversations.start(awb="DLV1", phone=PHONE)
    await asyncio.gather(*(channel.send(c.id, str(i)) for i in range(20)))
    assert [m.seq for m in await conversations.messages(c.id)] == list(range(1, 21))


async def test_stop_silences_every_shipment_of_that_customer() -> None:
    conversations, channel, _ = _make()
    first = await conversations.start(awb="DLV1", phone=PHONE)
    second = await conversations.start(awb="DLV2", phone="9000000001")
    other = await conversations.start(awb="DLV3", phone="9000000002")
    await conversations.opt_out(first.id)
    later = await conversations.start(awb="DLV4", phone="090000-00001")
    for c in (first, second, later):
        assert not await channel.send(c.id, "hello")
        assert not await channel.send(c.id, "hello", sender="ops")
        assert await conversations.messages(c.id) == []
    assert await channel.send(other.id, "hello")


@pytest.mark.parametrize("status", ["human", "closed"])
async def test_the_agent_is_silent_once_it_no_longer_owns_the_conversation(status: str) -> None:
    conversations, channel, _ = _make()
    c = await conversations.start(awb="DLV1", phone=PHONE)
    await conversations.update(c.id, status=status)
    assert not await channel.send(c.id, "hello")
    assert await channel.send(c.id, "hello from ops", sender="ops")


async def test_no_phone_number_is_stored() -> None:
    conversations, channel, store = _make()
    c = await conversations.start(awb="DLV1", phone=PHONE, key="NDR1")
    await conversations.opt_out(c.id)
    saved = str([i.value | {"key": i.key} for i in await store.asearch(("ndr",), limit=100)])
    assert "90000" not in saved and "00001" not in saved


async def test_a_repeated_key_returns_the_same_conversation() -> None:
    conversations, _, _ = _make()
    a, b = await asyncio.gather(
        conversations.start(awb="DLV1", phone=PHONE, key="NDR1"),
        conversations.start(awb="DLV1", phone=PHONE, key="NDR1"),
    )
    assert a == b
    assert (await conversations.start(awb="DLV1", phone=PHONE)).id != a.id
    assert len(await conversations.all()) == 2


async def test_update_changes_only_what_is_given() -> None:
    conversations, _, _ = _make()
    c = await conversations.start(awb="DLV1", phone=PHONE)
    await conversations.update(c.id, status="human")
    updated = await conversations.update(c.id, language="ta")
    assert (updated.status, updated.language) == ("human", "ta")


async def test_bad_input_is_refused() -> None:
    conversations, channel, _ = _make()
    with pytest.raises(ValueError):
        await conversations.start(awb="DLV1", phone="12345")
    with pytest.raises(KeyError):
        await channel.send("c-missing", "hello")
    with pytest.raises(ValueError):
        ConversationStore(InMemoryStore(), secret=b"")
