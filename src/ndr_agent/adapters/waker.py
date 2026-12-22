"""The in-process `Waker`: turns now, and reminders that survive a restart.

`deliver(target, message)` does the work and returns only when it is done, so a wake-up counts as
delivered after the message went out, not when it started. If it raises, a reminder is retried and
stays saved. A sent mark is kept in the store, so a restart does not send it again. One gap is left:
a crash between sending and saving the mark repeats that send.

`message` is passed through as given, so a reminder can be fixed text that costs no model call.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from typing import Any

from ndr_agent.harness.protocols import WakeReceipt, WakeTarget

_LOGGER = logging.getLogger(__name__)

REMINDERS = ("ndr", "reminders")
SENT = ("ndr", "woken")
#: Waits between attempts at a reminder that failed. After the last, `restore()` tries it again.
RETRY_SECONDS = (30.0, 120.0, 600.0)
_PAGE = 500

Deliver = Callable[[WakeTarget, str], Awaitable[None]]


class InProcessWaker:
    """`store` is a LangGraph store; reminders survive a restart only if it does."""

    def __init__(
        self,
        deliver: Deliver,
        store: Any,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        retry_seconds: Sequence[float] = RETRY_SECONDS,
    ) -> None:
        self._deliver = deliver
        self._store = store
        self._sleep = sleep
        self._clock = clock
        self._retry = tuple(retry_seconds)
        self._timers: dict[str, asyncio.Task[None]] = {}
        #: Reminders being delivered right now: `cancel` must not cut one off halfway.
        self._sending: set[str] = set()
        self._locks: dict[str, asyncio.Lock] = {}

    async def wake(self, target: WakeTarget, message: str, *, dedupe_key: str) -> WakeReceipt:
        async with self._locks.setdefault(dedupe_key, asyncio.Lock()):
            if await self._store.aget(SENT, dedupe_key) is not None:
                return WakeReceipt(True, detail="already sent")
            try:
                await self._deliver(target, message)
            except Exception as error:  # noqa: BLE001 - the caller retries
                # The type only: the text of an error can carry customer details.
                _LOGGER.warning("[waker] delivery failed: %s", type(error).__name__)
                return WakeReceipt(False, detail=type(error).__name__)
            await self._store.aput(SENT, dedupe_key, {"at": self._clock().isoformat()})
        return WakeReceipt(True)

    async def schedule(self, target: WakeTarget, at: datetime, message: str) -> str:
        """`at` must carry a timezone."""
        if at.tzinfo is None:
            raise ValueError("a reminder time needs a timezone")
        schedule_id = f"w-{uuid.uuid4().hex}"
        await self._store.aput(
            REMINDERS,
            schedule_id,
            {
                "thread_id": target.thread_id,
                "channel": target.channel,
                "at": at.isoformat(),
                "message": message,
            },
        )
        self._arm(schedule_id, target, at, message)
        return schedule_id

    async def cancel(self, schedule_id: str) -> None:
        await self._store.adelete(REMINDERS, schedule_id)
        if schedule_id not in self._sending and (timer := self._timers.pop(schedule_id, None)):
            timer.cancel()

    async def restore(self) -> int:
        """Set the timers again after a restart; an overdue reminder fires at once."""
        saved: list[Any] = []
        while page := await self._store.asearch(REMINDERS, limit=_PAGE, offset=len(saved)):
            saved.extend(page)
        restored = 0
        for item in saved:
            if item.key in self._timers:
                continue
            value = item.value
            target = WakeTarget(value["thread_id"], channel=value["channel"])
            self._arm(item.key, target, datetime.fromisoformat(value["at"]), value["message"])
            restored += 1
        return restored

    def pending(self) -> int:
        return len(self._timers)

    async def aclose(self) -> None:
        """Stop the timers. The saved reminders stay for the next `restore()`."""
        timers = list(self._timers.values())
        for timer in timers:
            timer.cancel()
        await asyncio.gather(*timers, return_exceptions=True)
        self._timers.clear()

    def _arm(self, schedule_id: str, target: WakeTarget, at: datetime, message: str) -> None:
        async def fire() -> None:
            waits = (max(0.0, (at - self._clock()).total_seconds()), *self._retry)
            try:
                for wait in waits:
                    await self._sleep(wait)
                    if await self._store.aget(REMINDERS, schedule_id) is None:
                        return  # cancelled
                    self._sending.add(schedule_id)
                    try:
                        receipt = await self.wake(
                            target, message, dedupe_key=f"reminder:{schedule_id}"
                        )
                    finally:
                        self._sending.discard(schedule_id)
                    if receipt.delivered:
                        await self._store.adelete(REMINDERS, schedule_id)
                        return
                _LOGGER.warning("[waker] reminder %s not sent; kept for restart", schedule_id)
            finally:
                self._timers.pop(schedule_id, None)

        self._timers[schedule_id] = asyncio.get_running_loop().create_task(fire())
