"""A TMS write as a harness outside job: keep going until the TMS shows it, never write it twice.

The TMS does not dedupe on `Idempotency-Key` in the sandbox, and it sometimes loses the response to a
write that succeeded. So every attempt first asks whether the write is already there.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from ndr_agent.harness.offload import JobProgress


class PermanentWriteError(Exception):
    """The TMS refused the write (a bad date, an unserved pincode): retrying cannot help."""


class ConfirmedWrite:
    """An `OutsideJob`. `is_applied` reads the shipment's timeline; `apply` makes the write.

    A failed `is_applied` raises and nothing is written: without the check a write could double.
    """

    def __init__(
        self,
        key: str,
        *,
        apply: Callable[[], Awaitable[None]],
        is_applied: Callable[[], Awaitable[bool]],
        max_attempts: int = 5,
    ) -> None:
        self.key = key
        self.attempts = 0
        self._apply = apply
        self._is_applied = is_applied
        self._max = max_attempts
        self._refused = ""
        self._last_error = ""

    async def submit(self) -> str:
        try:
            await self.poll()
        except Exception as error:  # noqa: BLE001 - the watch polls again
            self._last_error = type(error).__name__
        return self.key

    async def poll(self) -> JobProgress:
        if await self._is_applied():
            return JobProgress("done", output=self.key)
        if self._refused:
            return JobProgress("failed", error=self._refused)
        if self.attempts >= self._max:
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
        return JobProgress("running", note=f"attempt {self.attempts}, waiting to confirm")

    async def cancel(self) -> None:
        """The TMS has no way to take a write back."""
