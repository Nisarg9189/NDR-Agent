"""The NDR feed as a harness watch: poll the TMS, hand on each new failed delivery once.

The webhook can drop events, so polling is the source of truth. Every successful poll prints a line,
which resets the watch's stall timer: a quiet feed is healthy, and only a TMS that stops answering
trips `WATCH_STALLED`.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Protocol

from ndr_agent.harness import events as ev

SEEN = ("ndr", "seen")


class NdrFeed(Protocol):
    async def open_ndrs(self) -> Sequence[Mapping[str, Any]]:
        """Every open NDR, all pages. Retries and rate limiting are the client's job."""
        ...


class NdrFeedSource:
    """A `WatchSource` over `NdrFeed`.

    `on_new` starts the rescue. An NDR is marked seen only after it returns, so a crash repeats it
    rather than losing it: `on_new` must be safe to call twice.
    """

    def __init__(
        self,
        feed: NdrFeed,
        store: Any,
        on_new: Callable[[Mapping[str, Any]], Awaitable[None]],
        *,
        bus: ev.EventBus | None = None,
    ) -> None:
        self._feed = feed
        self._store = store
        self._on_new = on_new
        self._bus = bus or ev.BUS
        self.closed = False
        self.note = ""

    async def read(self) -> str:
        new = failed = 0
        for ndr in await self._feed.open_ndrs():
            ndr_id = str(ndr["ndr_id"])
            if await self._store.aget(SEEN, ndr_id) is not None:
                continue
            try:
                await self._on_new(ndr)
            except Exception:  # noqa: BLE001 - one bad shipment must not hold up the rest
                failed += 1
                continue
            # Ids and codes only: the customer's details stay out of the event log.
            data = {key: ndr.get(key) for key in ("ndr_id", "awb", "reason_code", "attempt_no")}
            self._bus.publish(
                ev.Event(
                    ev.NDR_RECEIVED,
                    str(ndr["awb"]),
                    ndr_id,
                    label=str(ndr.get("reason_code", "")),
                    data=data,
                )
            )
            await self._store.aput(SEEN, ndr_id, {"awb": ndr["awb"]})
            new += 1
        self.note = f"{failed} shipments could not be started" if failed else ""
        return f"polled: {new} new, {failed} not started\n"
