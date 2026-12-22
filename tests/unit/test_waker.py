from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from langgraph.store.memory import InMemoryStore

from ndr_agent.adapters.waker import REMINDERS, InProcessWaker
from ndr_agent.harness.protocols import Waker, WakeTarget

NOW = datetime(2026, 12, 22, 10, 0, tzinfo=UTC)
TARGET = WakeTarget("DLV0001", channel="web")


class Customer:
    """Receives what is delivered; fails the first `failures` times."""

    def __init__(self, failures: int = 0) -> None:
        self.failures = failures
        self.got: list[tuple[str, str]] = []

    async def deliver(self, target: WakeTarget, message: str) -> None:
        await asyncio.sleep(0)
        if self.failures:
            self.failures -= 1
            raise RuntimeError("channel down")
        self.got.append((target.thread_id, message))


class Sleeper:
    """Records each wait and returns at once, or holds forever when `held`."""

    def __init__(self, held: bool = False) -> None:
        self.held = held
        self.waits: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)
        if self.held:
            await asyncio.Event().wait()


def _waker(customer: Customer, store: InMemoryStore, sleeper: Sleeper) -> InProcessWaker:
    return InProcessWaker(customer.deliver, store, sleep=sleeper, clock=lambda: NOW)


async def _settle(waker: InProcessWaker) -> None:
    for _ in range(200):
        if not waker.pending():
            return
        await asyncio.sleep(0)
    raise AssertionError("a reminder is still pending")


async def _saved(store: InMemoryStore) -> int:
    return len(await store.asearch(REMINDERS, limit=2000))


async def test_a_reminder_is_sent_at_its_time_and_then_forgotten() -> None:
    customer, store, sleeper = Customer(), InMemoryStore(), Sleeper()
    waker = _waker(customer, store, sleeper)
    await waker.schedule(TARGET, NOW + timedelta(hours=2), "reminder")
    await _settle(waker)
    assert customer.got == [("DLV0001", "reminder")] and sleeper.waits == [7200]
    assert await _saved(store) == 0
    assert isinstance(waker, Waker)


async def test_a_failed_reminder_is_retried() -> None:
    customer, store, sleeper = Customer(failures=2), InMemoryStore(), Sleeper()
    waker = _waker(customer, store, sleeper)
    await waker.schedule(TARGET, NOW, "reminder")
    await _settle(waker)
    assert len(customer.got) == 1 and sleeper.waits == [0, 30, 120]
    assert await _saved(store) == 0


async def test_a_reminder_that_never_sends_stays_saved_for_the_next_start() -> None:
    customer, store = Customer(failures=4), InMemoryStore()
    waker = _waker(customer, store, Sleeper())
    await waker.schedule(TARGET, NOW, "reminder")
    await _settle(waker)
    assert customer.got == [] and await _saved(store) == 1

    later = _waker(customer, store, Sleeper())
    assert await later.restore() == 1
    await _settle(later)
    assert len(customer.got) == 1 and await _saved(store) == 0


async def test_a_cancelled_reminder_is_not_sent() -> None:
    customer, store = Customer(), InMemoryStore()
    waker = _waker(customer, store, Sleeper(held=True))
    schedule_id = await waker.schedule(TARGET, NOW + timedelta(hours=2), "reminder")
    await waker.cancel(schedule_id)
    await waker.cancel(schedule_id)
    assert customer.got == [] and waker.pending() == 0 and await _saved(store) == 0


async def test_restore_sets_every_timer_again() -> None:
    customer, store = Customer(), InMemoryStore()
    first = _waker(customer, store, Sleeper(held=True))
    for _ in range(1200):
        await first.schedule(TARGET, NOW + timedelta(hours=1), "reminder")
    await first.aclose()

    second = _waker(customer, store, Sleeper(held=True))
    assert await second.restore() == 1200
    assert await second.restore() == 0
    await second.aclose()


async def test_one_key_is_delivered_once_even_after_a_restart_or_at_the_same_moment() -> None:
    customer, store = Customer(), InMemoryStore()
    waker = _waker(customer, store, Sleeper())
    receipts = await asyncio.gather(
        waker.wake(TARGET, "hello", dedupe_key="k"), waker.wake(TARGET, "hello", dedupe_key="k")
    )
    again = await _waker(customer, store, Sleeper()).wake(TARGET, "hello", dedupe_key="k")
    assert all(r.delivered for r in receipts) and again.delivered
    assert len(customer.got) == 1


async def test_a_failed_wake_reports_it_and_can_be_tried_again() -> None:
    customer, store = Customer(failures=1), InMemoryStore()
    waker = _waker(customer, store, Sleeper())
    assert not (await waker.wake(TARGET, "hello", dedupe_key="k")).delivered
    assert (await waker.wake(TARGET, "hello", dedupe_key="k")).delivered


async def test_a_time_without_a_timezone_is_refused() -> None:
    waker = _waker(Customer(), InMemoryStore(), Sleeper())
    with pytest.raises(ValueError, match="timezone"):
        await waker.schedule(TARGET, datetime(2026, 12, 22, 12, 0), "reminder")
