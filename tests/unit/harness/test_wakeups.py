"""Check-ins: they fire once when due, can be cancelled, and fire late after a restart instead of
never. Every test runs on an in-memory store; a timer that must fire is due at once."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from langgraph.store.memory import InMemoryStore

from ndr_agent.harness import events as ev
from ndr_agent.harness import ledger, wakeups
from ndr_agent.harness.policy import Delivery, decide
from ndr_agent.harness.wakeups import Wakeup

HOUR = 3600.0


@pytest.fixture(autouse=True)
def _no_timers_left() -> Iterator[None]:
    """The timers live in a module-wide dict, so one test must not see another's."""
    wakeups.WAKEUPS.clear()
    yield
    wakeups.WAKEUPS.clear()


@pytest.fixture
def heard() -> list[ev.Event]:
    return []


@pytest.fixture
def bus(heard: list[ev.Event]) -> ev.EventBus:
    bus = ev.EventBus()
    bus.subscribe(heard.append)
    return bus


def _wakeup(
    store: Any = None, *, id: str = "w-1", thread: str = "t-1", due_in: float = HOUR
) -> Wakeup:
    now = time.time()
    return Wakeup(
        id=id,
        thread_id=thread,
        due_at=now + due_in,
        prompt="Look at this parcel again.",
        reason="slot at 5 pm",
        set_at=now,
        store=store,
        meta={"target": "lead"},
    )


async def _saved(store: InMemoryStore) -> dict[str, dict[str, Any]]:
    return {item.key: item.value for item in await store.asearch(ledger.WAKEUP_LEDGER)}


async def _until(check: Callable[[], bool], timeout: float = 5.0) -> None:
    async def wait() -> None:
        while not check():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(wait(), timeout)


async def _sweep(store: InMemoryStore, *, now: float) -> list[tuple[str, dict[str, Any]]]:
    """What a process finds in the store, holding only the timers it has itself."""
    found: list[tuple[str, dict[str, Any]]] = []

    async def on_wakeup(key: str, value: dict[str, Any]) -> None:
        found.append((key, value))

    async def on_task(key: str, value: dict[str, Any]) -> None:
        raise AssertionError(f"no helper was started, found {key}")

    await ledger.sweep(
        store,
        on_task=on_task,
        on_wakeup=on_wakeup,
        held_wakeups=wakeups.WAKEUPS.__contains__,
        now=now,
    )
    return found


async def test_a_check_in_waits_until_it_is_due(bus, heard) -> None:
    store = InMemoryStore()
    wakeup = _wakeup(store)
    await wakeups.schedule(wakeup, bus=bus)
    await asyncio.sleep(0.02)

    assert [e.kind for e in heard] == [ev.WAKEUP_SET]
    assert heard[0].data == {"due_at": wakeup.due_at, "reason": "slot at 5 pm"}
    assert wakeups.pending("t-1") == [wakeup]
    assert (await _saved(store))["w-1"] == wakeup.value()
    assert wakeup.value()["target"] == "lead"  # what a later process needs to reach the lead


async def test_a_due_check_in_wakes_the_lead_once_with_its_note(bus, heard) -> None:
    store = InMemoryStore()
    await wakeups.schedule(_wakeup(store, due_in=0.05), bus=bus)
    await _until(lambda: len(heard) == 2)
    await asyncio.sleep(0.02)

    [_, due] = heard
    assert (due.kind, due.thread_id, due.source) == (ev.WAKEUP_DUE, "t-1", "w-1")
    assert due.text == "Look at this parcel again."
    assert due.label == "slot at 5 pm"
    assert decide(due).delivery is Delivery.NOW
    assert time.time() >= due.data["due_at"]
    assert wakeups.pending("t-1") == []
    assert await _saved(store) == {}


async def test_a_check_in_already_past_due_fires_at_once(bus, heard) -> None:
    await wakeups.schedule(_wakeup(due_in=-HOUR), bus=bus)
    await _until(lambda: ev.WAKEUP_DUE in [e.kind for e in heard])


async def test_a_cancelled_check_in_never_fires(bus, heard) -> None:
    store = InMemoryStore()
    await wakeups.schedule(_wakeup(store, due_in=0.05), bus=bus)
    assert wakeups.cancel("w-1", "t-1", bus=bus)
    await asyncio.sleep(0.12)

    assert [e.kind for e in heard] == [ev.WAKEUP_SET, ev.WAKEUP_CANCELLED]
    assert wakeups.pending("t-1") == []
    assert await _saved(store) == {}  # a restart does not bring it back
    assert not wakeups.cancel("w-1", "t-1", bus=bus)


async def test_a_check_in_cancelled_while_it_is_being_saved_never_fires(bus, heard) -> None:
    class SlowStore(InMemoryStore):
        async def aput(self, *args: Any, **kwargs: Any) -> None:
            await asyncio.sleep(0.03)
            await super().aput(*args, **kwargs)

    store = SlowStore()
    scheduling = asyncio.create_task(wakeups.schedule(_wakeup(store, due_in=0.05), bus=bus))
    await asyncio.sleep(0.01)
    assert wakeups.cancel("w-1", "t-1", bus=bus)
    await scheduling
    await asyncio.sleep(0.12)

    assert [e.kind for e in heard] == [ev.WAKEUP_CANCELLED]
    assert await _saved(store) == {}


async def test_another_threads_check_in_is_neither_listed_nor_cancelled(bus, heard) -> None:
    await wakeups.schedule(_wakeup(id="w-1", thread="t-1"), bus=bus)
    await wakeups.schedule(_wakeup(id="w-2", thread="t-2"), bus=bus)

    assert not wakeups.cancel("w-2", "t-1", bus=bus)
    assert not wakeups.cancel("w-none", "t-1", bus=bus)
    assert [w.id for w in wakeups.pending("t-1")] == ["w-1"]
    assert [w.id for w in wakeups.pending("t-2")] == ["w-2"]
    assert ev.WAKEUP_CANCELLED not in [e.kind for e in heard]


async def test_a_check_in_a_restart_swallowed_fires_late(bus, heard) -> None:
    store = InMemoryStore()
    wakeup = _wakeup(store)
    await wakeups.schedule(wakeup, bus=bus)
    assert await _sweep(store, now=wakeup.due_at + 120) == []  # this process still holds the timer

    assert wakeup.handle is not None
    wakeup.handle.cancel()  # the process goes away, and its timers with it
    wakeups.WAKEUPS.clear()
    assert await _sweep(store, now=wakeup.due_at - 120) == []  # not due yet
    [(key, value)] = await _sweep(store, now=wakeup.due_at + 120)
    assert await _sweep(store, now=wakeup.due_at + 240) == []  # found once

    names = ("thread_id", "due_at", "prompt", "reason", "set_at")
    wakeups.fire(Wakeup(id=key, **{n: value[n] for n in names}), bus=bus, late=True)
    assert heard[-1].kind == ev.WAKEUP_DUE
    assert heard[-1].text == "Look at this parcel again."
    assert heard[-1].label == "slot at 5 pm, fired late after a restart"


async def test_a_store_that_is_down_does_not_stop_the_timer(bus, heard) -> None:
    class Down:
        async def aput(self, *_: Any) -> None:
            raise ConnectionError

        adelete = aput

    await wakeups.schedule(_wakeup(Down(), due_in=0.02), bus=bus)
    await _until(lambda: ev.WAKEUP_DUE in [e.kind for e in heard])
