from __future__ import annotations

import logging

import httpx
import pytest

from ndr_agent.adapters.tms import (
    LIVE_RESERVE,
    RateLimiter,
    TmsClient,
    TmsRefused,
    TmsUnavailable,
    limiter_for,
)
from tests.fake_tms import FakeTms

AWB = "DLV0001"


class Clock:
    """Time that moves only when something sleeps."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def _client(tms: FakeTms, clock: Clock | None = None, *, limit: int = 1000) -> TmsClient:
    clock = clock or Clock()
    limiter = RateLimiter(limit, clock=clock, sleep=clock.sleep)
    return TmsClient("key", transport=tms.transport(), limiter=limiter, sleep=clock.sleep)


async def _run(write) -> str:
    """Poll a write as the harness does, until it settles."""
    await write.submit()
    while (progress := await write.poll()).state == "running":
        pass
    return progress.state


async def test_the_feed_reads_every_page() -> None:
    tms = FakeTms(120)
    ndrs = await _client(tms).open_ndrs()
    assert [n["awb"] for n in ndrs] == tms.awbs
    assert len(tms.calls) == 3


async def test_a_read_is_retried_through_server_errors_and_timeouts() -> None:
    tms = FakeTms()
    tms.fail_next("GET", "500")
    tms.fail_next("GET", "timeout")
    assert (await _client(tms).shipment(AWB))["awb"] == AWB
    assert len(tms.calls) == 3


async def test_a_read_that_keeps_failing_gives_up() -> None:
    tms = FakeTms()
    for _ in range(5):
        tms.fail_next("GET", "500")
    with pytest.raises(TmsUnavailable, match="500"):
        await _client(tms).shipment(AWB)


async def test_a_429_waits_for_retry_after_even_on_a_write() -> None:
    tms, clock = FakeTms(), Clock()
    tms.fail_next("POST", "429")
    assert await _run(_client(tms, clock).switch_to_prepaid(AWB)) == "done"
    assert 7 in clock.slept
    assert tms.shipments[AWB]["payment_mode"] == "PREPAID_PENDING"


@pytest.mark.parametrize("fault", ["lost", "500", "timeout"])
async def test_a_failed_write_ends_up_applied_exactly_once(fault: str) -> None:
    tms = FakeTms()
    tms.fail_next("POST", fault)
    assert await _run(_client(tms).reschedule(AWB, "2026-12-23", "morning")) == "done"
    events = [e["event"] for e in tms.shipments[AWB]["timeline"]]
    assert events.count("REATTEMPT_SCHEDULED") == 1
    assert len(tms.writes()) == (1 if fault == "lost" else 2)


async def test_a_write_outlasts_a_few_seconds_of_errors(caplog: pytest.LogCaptureFixture) -> None:
    tms, clock = FakeTms(), Clock()

    def down_at_first(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and clock.now < 1005:
            return httpx.Response(503)
        return tms._handle(request)

    client = _client(tms, clock)
    client._http = httpx.AsyncClient(
        base_url="http://tms", transport=httpx.MockTransport(down_at_first)
    )
    with caplog.at_level(logging.WARNING):
        assert await _run(client.confirm_rto(AWB, "asked for it")) == "done"
    assert len(tms.writes()) == 1 and clock.now < 1010
    assert "attempt 1 failed: POST /v1/shipments/DLV0001/rto: 503" in caplog.text


async def test_a_write_already_in_the_tms_is_not_sent() -> None:
    tms = FakeTms()
    client = _client(tms)
    await _run(client.reschedule(AWB, "2026-12-23", "morning", note="gate 2"))
    await _run(client.reschedule(AWB, "2026-12-23", "morning"))
    assert len(tms.writes()) == 1
    await _run(client.reschedule(AWB, "2026-12-24", "evening"))
    assert len(tms.writes()) == 2


async def test_every_kind_of_write_is_confirmed_from_the_shipment() -> None:
    tms = FakeTms()
    client = _client(tms)
    writes = [
        client.update_address(AWB, line1="Flat 2", city="Mumbai", pincode="400013"),
        client.switch_to_prepaid(AWB),
        client.confirm_rto(AWB, "not ordered"),
        client.opt_out(AWB),
    ]
    for write in writes:
        assert await _run(write) == "done"
        assert await _run(write) == "done"
    assert len(tms.writes()) == 4


async def test_a_refused_write_fails_once_without_leaking_the_address() -> None:
    tms = FakeTms()
    client = _client(tms)
    await _run(client.opt_out(AWB))
    write = client.update_address(AWB, line1="12 Secret Lane", city="Pune", pincode="411001")
    await write.submit()
    progress = await write.poll()
    assert progress.state == "failed" and progress.error == "409 OPTED_OUT"
    assert len(tms.writes()) == 2 and "Secret" not in write.key


async def test_an_unknown_shipment_is_refused_and_an_awb_cannot_change_the_route() -> None:
    tms = FakeTms()
    client = _client(tms)
    with pytest.raises(TmsRefused, match="404 NOT_FOUND"):
        await client.shipment("../ndr")
    with pytest.raises(TmsRefused):
        await client.shipment("..")
    assert tms.calls == [("GET", "/v1/shipments/../ndr")]
    assert await client.ndr("NOPE") is None


async def test_the_limiter_holds_the_31st_request_for_the_window() -> None:
    clock = Clock()
    limiter = RateLimiter(clock=clock, sleep=clock.sleep)
    for _ in range(30):
        await limiter.acquire()
    assert clock.slept == []
    await limiter.acquire()
    assert clock.slept == [60]


async def test_the_feed_leaves_room_for_conversations() -> None:
    clock = Clock()
    limiter = RateLimiter(clock=clock, sleep=clock.sleep)
    for _ in range(30 - LIVE_RESERVE):
        await limiter.acquire(reserve=LIVE_RESERVE)
    for _ in range(LIVE_RESERVE):
        await limiter.acquire()
    assert clock.slept == []
    await limiter.acquire(reserve=LIVE_RESERVE)
    assert clock.slept == [60]


async def test_waiting_for_room_takes_no_slot() -> None:
    clock = Clock()
    limiter = RateLimiter(clock=clock, sleep=clock.sleep)
    for _ in range(30 - LIVE_RESERVE):
        await limiter.room(reserve=LIVE_RESERVE)
        await limiter.acquire()
    await limiter.room()
    assert clock.slept == []
    await limiter.room(reserve=LIVE_RESERVE)
    assert clock.slept == [60]


def test_clients_of_one_key_share_a_limiter() -> None:
    assert limiter_for("a") is limiter_for("a")
    assert limiter_for("a") is not limiter_for("b")
