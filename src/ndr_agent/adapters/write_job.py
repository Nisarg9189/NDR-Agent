"""A TMS write as a harness outside job: keep going until the TMS shows it, never write it twice.

The TMS does not dedupe on `Idempotency-Key` in the sandbox, and it sometimes loses the response to a
write that succeeded. So every attempt first asks whether the write is already there, after a pause
if the last one failed: five tries within three seconds all fell into one hiccup of the TMS.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable

from ndr_agent.harness.offload import JobProgress

_LOGGER = logging.getLogger(__name__)


class PermanentWriteError(Exception):
    """The TMS refused the write (a bad date, an unserved pincode): retrying cannot help."""


class ConfirmedWrite:
    """An `OutsideJob`. `is_applied` reads the shipment's timeline; `apply` makes the write.

    A failed `is_applied` raises and nothing is written: without the check a write could double.
    `pause` waits after the given failed attempt, before that check, so a write that lands late is
    still seen.
    """

    def __init__(
        self,
        key: str,
        *,
        apply: Callable[[], Awaitable[None]],
        is_applied: Callable[[], Awaitable[bool]],
        max_attempts: int = 5,
        pause: Callable[[int], Awaitable[None]] | None = None,
    ) -> None:
        self.key = key
        self.attempts = 0
        self._apply = apply
        self._is_applied = is_applied
        self.max_attempts = max_attempts
        self._pause = pause
        self._failed = False
        self._refused = ""
        self._last_error = ""

    async def submit(self) -> str:
        try:
            await self.poll()
        except Exception as error:  # noqa: BLE001 - the watch polls again
            self._last_error = type(error).__name__
        return self.key

    async def poll(self) -> JobProgress:
        if self._failed and self._pause:
            await self._pause(self.attempts)
        self._failed = False
        if await self._is_applied():
            return JobProgress("done", output=self.key)
        if self._refused:
            return JobProgress("failed", error=self._refused)
        if self.attempts >= self.max_attempts:
            return JobProgress(
                "failed", error=f"Not confirmed after {self.attempts} attempts: {self._last_error}"
            )
        self.attempts += 1
        try:
            await self._apply()
        except PermanentWriteError as error:
            self._refused = str(error)
        except Exception as error:  # noqa: BLE001 - it may still have landed: the next poll checks
            self._last_error = type(error).__name__
            self._failed = True
            _LOGGER.warning("[write] %s attempt %d failed: %s", self.key, self.attempts, error)
        return JobProgress("running", note=f"attempt {self.attempts}, waiting to confirm")

    async def cancel(self) -> None:
        """The TMS has no way to take a write back."""
