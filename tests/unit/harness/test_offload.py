"""Outside jobs: the runner over a fake job, and no sandbox."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

import pytest

from ndr_agent.harness import events as ev
from ndr_agent.harness.offload import JobProgress, OffloadRunner
from ndr_agent.harness.policy import Delivery, decide
from ndr_agent.harness.protocols import ExecResult
from ndr_agent.harness.watch import WatchRunner


class LocalShell:
    """A fake `SandboxExec`: the command runs in a local shell, as it would in the sandbox."""

    async def execute(self, command: str, *, timeout: int | None = None) -> ExecResult:
        process = await asyncio.create_subprocess_shell(
            command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        out, err = await asyncio.wait_for(process.communicate(), timeout or 30)
        output = out.decode(errors="replace")
        if err:
            output += ("\n" if output else "") + err.decode(errors="replace")
        return ExecResult(output=output, exit_code=process.returncode)


class FakeJob:
    """An outside job that reports the given states, one per poll, then the last one again."""

    def __init__(self, *states: JobProgress) -> None:
        self.states = list(states)
        self.cancelled = False

    async def submit(self) -> str:
        return "job-1"

    async def poll(self) -> JobProgress:
        return self.states.pop(0) if len(self.states) > 1 else self.states[0]

    async def cancel(self) -> None:
        self.cancelled = True


def _collect() -> tuple[ev.EventBus, list[ev.Event]]:
    bus, seen = ev.EventBus(), []
    bus.subscribe(seen.append)
    return bus, seen


def _kinds(events: list[ev.Event], kind: str) -> list[ev.Event]:
    return [e for e in events if e.kind == kind]


async def _until(check: Callable[[], bool], timeout: float = 5.0) -> None:
    async def wait() -> None:
        while not check():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(wait(), timeout)


@pytest.fixture
def offload():
    runner = OffloadRunner(WatchRunner())
    yield runner
    runner.watches.clear()


async def _ended(offload: OffloadRunner, watch_id: str) -> None:
    record = offload.watches.get(watch_id)
    assert record is not None and record.handle is not None
    await asyncio.wait_for(record.handle, 10)


# -- the runner ---------------------------------------------------------------------------------


async def test_an_outside_job_publishes_the_same_events_as_a_watch(offload) -> None:
    bus, events = _collect()
    job = FakeJob(
        JobProgress("queued", note="waiting for a send slot"),
        JobProgress("running", 0.5, cost_usd=0.02, note="600/1200 contacted, $0.02"),
        JobProgress("done", 1.0, output="DLV100:reattempt", cost_usd=0.04),
    )
    watch_id = await offload.start("t-1", job, label="remote final", poll_seconds=0.01, bus=bus)
    await _ended(offload, watch_id)

    started, queued, running, done = events
    assert started.kind == ev.WATCH_STARTED and started.data["job_id"] == "job-1"
    assert queued.kind == ev.WATCH_PROGRESS and queued.data["phase"] == "queued"
    assert running.data["fraction"] == 0.5 and running.data["cost_usd"] == 0.02
    assert "600/1200 contacted" in running.text
    assert done.kind == ev.WATCH_DONE and done.text == "Output: DLV100:reattempt"
    assert done.data["cost_usd"] == 0.04 and decide(done).delivery is Delivery.NOW
    assert offload.list("t-1")[0].id == watch_id


async def test_a_failed_job_is_an_error_and_a_stuck_one_can_be_stopped(offload) -> None:
    bus, events = _collect()
    failed = FakeJob(JobProgress("failed", 0.3, error="The write failed: the TMS timed out"))
    watch_id = await offload.start("t-1", failed, label="x", poll_seconds=0.01, bus=bus)
    await _ended(offload, watch_id)
    assert events[-1].kind == ev.WATCH_ERROR and "the TMS timed out" in events[-1].text
    assert await offload.cancel(watch_id) and not failed.cancelled  # it had already ended

    stuck = FakeJob(JobProgress("running", 0.1))
    watch_id = await offload.start("t-1", stuck, label="y", poll_seconds=0.01, bus=bus)
    await _until(lambda: offload.watches.get(watch_id).polls > 1)
    assert await offload.cancel(watch_id) and stuck.cancelled
    await asyncio.sleep(0.02)
    assert events[-1].kind == ev.TASK_CANCELLED and events[-1].source == watch_id
    assert not await offload.cancel("r-nothing")


async def test_a_submit_that_fails_raises_and_starts_nothing(offload) -> None:
    class Refused(FakeJob):
        async def submit(self) -> str:
            raise RuntimeError("no credentials")

    with pytest.raises(RuntimeError, match="no credentials"):
        await offload.start("t-1", Refused(JobProgress("running")), label="x")
    assert offload.watches.list("t-1") == []


# -- a command detached in the sandbox (a local shell here) -------------------------------------
