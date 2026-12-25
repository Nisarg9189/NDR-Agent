"""The event log takes out exactly what it put in."""

from __future__ import annotations

from langgraph.store.memory import InMemoryStore

from ndr_agent.harness import events as ev


async def test_an_event_can_be_deleted_whatever_its_id_looks_like() -> None:
    log = ev.EventLog(InMemoryStore())
    for event_id in ("095527493186", "9302feabe486"):  # the first looks like an ID number
        await log.append(ev.Event(ev.SHIPMENT_ACTION, "DLV1", "rescue", id=event_id))
    (first, second) = await log.read("DLV1")
    assert first.id == "095527493186"
    await log.delete(first)
    assert await log.read("DLV1") == [second]
