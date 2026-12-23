"""What the model has cost so far, live and after a restart.

The harness `Meter` sums the usage events the middleware publishes. Each event is also written to
the harness `EventLog` in the store, and read back at startup. Every figure is an estimate from the
list prices in `config/prices.toml`, for the model only; calls that failed report no usage.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from ndr_agent.harness import events as ev
from ndr_agent.harness.meter import Meter

# uvicorn's logger, so the line shows in the server's terminal.
_LOGGER = logging.getLogger("uvicorn.error")

#: Set `NDR_INR_PER_USD` to the day's rate.
INR_PER_USD = 88.0


@dataclass(frozen=True)
class Spend:
    conversations: int
    calls: int
    input_tokens: int
    output_tokens: int
    usd: float
    inr: float


class Costs:
    """Subscribes to `bus`; `load` brings back what an earlier process spent."""

    def __init__(self, bus: ev.EventBus, store: Any, *, inr_per_usd: float = INR_PER_USD) -> None:
        self._log = ev.EventLog(store)
        self._meter = Meter(bus=None)
        self._threads: set[str] = set()
        self._inr = inr_per_usd
        bus.subscribe(self._on_event)

    async def load(self, thread_ids: Iterable[str]) -> None:
        for thread_id in thread_ids:
            for event in await self._log.read(thread_id):
                self._record(event)

    def spend(self, thread_id: str | None = None) -> Spend:
        """One conversation's, or everything's."""
        threads = self._threads if thread_id is None else self._threads & {thread_id}
        totals = [self._meter.summary(t) for t in threads]
        usd = sum(t.usd for t in totals)
        return Spend(
            conversations=len(totals),
            calls=sum(t.calls for t in totals),
            input_tokens=sum(t.input_tokens for t in totals),
            output_tokens=sum(t.output_tokens for t in totals),
            usd=round(usd, 6),
            inr=round(usd * self._inr, 4),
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

    def _record(self, event: ev.Event) -> None:
        if event.kind == ev.USAGE and event.thread_id:
            self._threads.add(event.thread_id)
            self._meter.record(event)
