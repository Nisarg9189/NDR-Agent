"""What the model has cost so far, live and after a restart.

The harness `Meter` sums the usage events the middleware publishes. Each event is also written to
the harness `EventLog` in the store, and read back at startup. Every figure is an estimate from the
list prices in `config/prices.toml`; calls that failed report no usage.

The GPU that hides addresses is counted apart and never added in, in two ways: the seconds it spent
answering, which is what a conversation is shown, and the seconds it was awake, which is what the
host bills. Awake time covers start-up and the idle minutes after the last message too.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from ndr_agent.harness import events as ev
from ndr_agent.harness.meter import Meter

# uvicorn's logger, so the line shows in the server's terminal.
_LOGGER = logging.getLogger("uvicorn.error")

#: Set `NDR_INR_PER_USD` to the day's rate.
INR_PER_USD = 88.0

#: A Modal L4 with its CPU and memory: $0.000206 for the GPU (modal.com/pricing, 2026-12-24), plus
#: the $0.00001 the other two added on the bill. Set `NDR_GPU_USD_PER_SECOND` for another host.
GPU_USD_PER_SECOND = 0.000216
_GPU = (("costs",), "gpu")


@dataclass(frozen=True)
class GpuTime:
    """Seconds, in all and by conversation."""

    worked: float = 0.0
    awake: float = 0.0
    worked_by: Mapping[str, float] = field(default_factory=dict)
    awake_by: Mapping[str, float] = field(default_factory=dict)

    def __add__(self, other: GpuTime) -> GpuTime:
        return GpuTime(
            self.worked + other.worked,
            self.awake + other.awake,
            _added(self.worked_by, other.worked_by),
            _added(self.awake_by, other.awake_by),
        )


def _added(a: Mapping[str, float], b: Mapping[str, float]) -> dict[str, float]:
    return {key: a.get(key, 0.0) + b.get(key, 0.0) for key in a.keys() | b.keys()}


@dataclass(frozen=True)
class Spend:
    conversations: int
    calls: int
    input_tokens: int
    output_tokens: int
    usd: float
    inr: float
    #: The masking GPU, which `usd` and `inr` leave out: while answering, and all the time awake.
    gpu_inr: float = 0.0
    gpu_awake_inr: float = 0.0


class Costs:
    """Subscribes to `bus`; `load` brings back what an earlier process spent."""

    def __init__(
        self,
        bus: ev.EventBus,
        store: Any,
        *,
        inr_per_usd: float = INR_PER_USD,
        gpu: Callable[[], GpuTime] = GpuTime,
        gpu_usd_per_second: float = GPU_USD_PER_SECOND,
    ) -> None:
        self._store = store
        self._gpu = gpu
        self._gpu_before = GpuTime()
        self._gpu_rate = gpu_usd_per_second
        self._log = ev.EventLog(store)
        self._meter = Meter(bus=None)
        self._threads: set[str] = set()
        self._inr = inr_per_usd
        bus.subscribe(self._on_event)

    async def load(self, thread_ids: Iterable[str]) -> None:
        if saved := await self._store.aget(*_GPU):
            value = saved.value
            self._gpu_before = GpuTime(
                worked=value.get("worked", 0.0),
                awake=value["seconds"],
                worked_by=value.get("worked_by", {}),
                awake_by=value.get("by", {}),
            )
        for thread_id in thread_ids:
            for event in await self._log.read(thread_id):
                self._record(event)

    async def save(self) -> None:
        """Keep the GPU time, so a restart does not forget it."""
        gpu = self._gpu_before + self._gpu()
        if gpu.awake:
            saved = {
                "seconds": gpu.awake,
                "by": dict(gpu.awake_by),
                "worked": gpu.worked,
                "worked_by": dict(gpu.worked_by),
            }
            await self._store.aput(*_GPU, saved)

    def spend(self, thread_id: str | None = None) -> Spend:
        """One conversation's, or everything's."""
        gpu = self._gpu_before + self._gpu()
        if thread_id is None:
            return self._spend(self._threads, gpu.worked, gpu.awake)
        return self._one(thread_id, gpu)

    def each(self, thread_ids: Iterable[str]) -> dict[str, Spend]:
        """Every one of these conversations', reading the GPU's time once."""
        gpu = self._gpu_before + self._gpu()
        return {thread_id: self._one(thread_id, gpu) for thread_id in thread_ids}

    def without(self, thread_ids: Iterable[str]) -> Spend:
        """Everything's but these conversations'."""
        left_out = set(thread_ids)
        gpu = self._gpu_before + self._gpu()
        worked = gpu.worked - sum(gpu.worked_by.get(t, 0.0) for t in left_out)
        awake = gpu.awake - sum(gpu.awake_by.get(t, 0.0) for t in left_out)
        return self._spend(self._threads - left_out, max(0.0, worked), max(0.0, awake))

    async def forget(self, thread_id: str) -> None:
        self._threads.discard(thread_id)
        for event in await self._log.read(thread_id):
            await self._log.delete(event)

    def _one(self, thread_id: str, gpu: GpuTime) -> Spend:
        return self._spend(
            self._threads & {thread_id},
            gpu.worked_by.get(thread_id, 0.0),
            gpu.awake_by.get(thread_id, 0.0),
        )

    def _spend(self, threads: set[str], worked: float, awake: float) -> Spend:
        totals = [self._meter.summary(t) for t in threads]
        usd = sum(t.usd for t in totals)
        rate = self._gpu_rate * self._inr
        return Spend(
            conversations=len(totals),
            calls=sum(t.calls for t in totals),
            input_tokens=sum(t.input_tokens for t in totals),
            output_tokens=sum(t.output_tokens for t in totals),
            usd=round(usd, 6),
            inr=round(usd * self._inr, 4),
            gpu_inr=round(worked * rate, 4),
            gpu_awake_inr=round(awake * rate, 4),
        )

    async def _on_event(self, event: ev.Event) -> None:
        if event.kind != ev.USAGE:
            return
        self._record(event)
        one, everything = self.spend(event.thread_id), self.spend()
        _LOGGER.info(
            "[cost] %s: ₹%.3f over %d calls | total ₹%.3f over %d conversations",
            event.thread_id[:10],
            one.inr,
            one.calls,
            everything.inr,
            everything.conversations,
        )
        await self._log.append(event)
        await self.save()

    def _record(self, event: ev.Event) -> None:
        if event.kind == ev.USAGE and event.thread_id:
            self._threads.add(event.thread_id)
            self._meter.record(event)
