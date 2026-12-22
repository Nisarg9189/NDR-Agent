"""The NDR pieces on the real harness runners, with a fake TMS that fails the way the real one does."""

from __future__ import annotations

import asyncio

from langgraph.store.memory import InMemoryStore

from ndr_agent.adapters.feed import NdrFeedSource
from ndr_agent.adapters.write_job import ConfirmedWrite, PermanentWriteError
from ndr_agent.harness import events as ev
from ndr_agent.harness.offload import OffloadRunner
from ndr_agent.harness.privacy import mask, mask_text
from ndr_agent.harness.watch import HeartbeatParser, WatchRunner

NDR = {
    "ndr_id": "N1",
    "awb": "A1",
    "reason_code": "ADDRESS_ISSUE",
    "attempt_no": 1,
    "customer": {"name": "Test", "phone": "9167021521"},
}


def test_phones_are_masked_and_ids_are_not() -> None:
    for phone in ("9167021521", "+91 91670 21521", "91670-21521", "९१६७०२१५२१"):
        assert "[phone" in mask_text(f"call {phone}.")
    for kept in ("DLVB51E100000", "pincode 400013", "order 12345678901234", "2026-12-23"):
        assert mask_text(kept) == kept
    assert mask({"a": ["9167021521"], "n": 3}) == {"a": ["[phone ••1]"], "n": 3}


async def test_event_log_stores_masked_text() -> None:
    log = ev.EventLog(InMemoryStore())
    await log.append(ev.Event(ev.PIPELINE_STEP, "A1", "p-1", text="my number is 9167021521"))
    assert "9167021521" not in (await log.read("A1"))[0].text


async def test_feed_hands_on_each_ndr_once_and_repeats_a_failed_start() -> None:
    class Feed:
        async def open_ndrs(self):
            return [NDR]

    started, fail = [], [True]

    async def on_new(ndr):
        if fail.pop() if fail else False:
            raise RuntimeError("down")
        started.append(ndr["awb"])

    bus, seen = ev.EventBus(), []
    bus.subscribe(seen.append)
    source = NdrFeedSource(Feed(), InMemoryStore(), on_new, bus=bus)
    assert "1 not started" in await source.read()
    assert "1 new" in await source.read()
    assert "0 new" in await source.read()
    assert started == ["A1"] and [e.kind for e in seen] == [ev.NDR_RECEIVED]
    assert "phone" not in str(seen[0].data)


async def test_feed_outage_trips_the_stall_alert() -> None:
    class Down:
        async def open_ndrs(self):
            raise ConnectionError("500")

    bus, seen = ev.EventBus(), []
    bus.subscribe(seen.append)
    runner = WatchRunner()
    runner.start(
        "intake",
        label="NDR feed",
        source=NdrFeedSource(Down(), InMemoryStore(), None),
        parser=HeartbeatParser(),
        poll_seconds=0.01,
        stall_seconds=0.03,
        bus=bus,
    )
    await asyncio.sleep(0.15)
    runner.clear()
    assert ev.WATCH_STALLED in [e.kind for e in seen]


async def run_job(job: ConfirmedWrite) -> str:
    bus, ended = ev.EventBus(), asyncio.get_running_loop().create_future()
    bus.subscribe(lambda e: e.terminal and not ended.done() and ended.set_result(e.kind))
    await OffloadRunner().start("A1", job, label="write", poll_seconds=0.01, bus=bus)
    return await asyncio.wait_for(ended, 2)


async def test_lost_response_is_not_written_twice() -> None:
    writes = []

    async def apply():
        writes.append(1)
        raise TimeoutError  # it landed, the response did not

    async def applied():
        return bool(writes)

    assert await run_job(ConfirmedWrite("k", apply=apply, is_applied=applied)) == ev.WATCH_DONE
    assert len(writes) == 1


async def test_write_retries_until_it_lands_and_gives_up_when_refused() -> None:
    tries = []

    async def flaky():
        tries.append(1)
        if len(tries) < 3:
            raise ConnectionError

    async def landed():
        return len(tries) >= 3

    assert await run_job(ConfirmedWrite("k", apply=flaky, is_applied=landed)) == ev.WATCH_DONE
    assert len(tries) == 3

    async def refused():
        raise PermanentWriteError("We do not deliver to this pincode")

    async def never():
        return False

    job = ConfirmedWrite("k2", apply=refused, is_applied=never)
    assert await run_job(job) == ev.WATCH_ERROR
    assert job.attempts == 1
