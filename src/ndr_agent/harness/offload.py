"""Outside jobs: work that runs somewhere other than a helper's turn, tracked like a watch.

A TMS write, or anything else with a submit and a status call, can run on after the turn ends. To the
lead they should all look the same: a percentage, an ETA, a cost when there is one, and an event
when the job finishes, fails or goes quiet. So an outside job is three calls, `submit`, `poll` and
`cancel` (the `OutsideJob` protocol), and `OffloadRunner` tracks it with the watcher
(`harness.watch`): each poll becomes a small JSON document (a `WatchSource`), read by one parser. A
job therefore publishes the same `WATCH_*` events as a watched log, with the same stall timer, and
the attention rule treats every job alike.
"""

from __future__ import annotations

import builtins
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from ndr_agent.harness import events as ev
from ndr_agent.harness.watch import (
    Beat,
    Update,
    WatchRecord,
    WatchRunner,
)

JobState = Literal["queued", "running", "done", "failed", "cancelled"]
ENDED = frozenset({"done", "failed", "cancelled"})


@dataclass(frozen=True)
class JobProgress:
    """Where an outside job stands.

    `output` is what it made (a file path, a URL) once done; `error` why it failed; `cost_usd` what
    it has cost so far when the provider says; `note` its latest status line (a log
    line).
    """

    state: JobState
    fraction: float | None = None
    eta_seconds: float | None = None
    output: str = ""
    error: str = ""
    cost_usd: float | None = None
    note: str = ""


@runtime_checkable
class OutsideJob(Protocol):
    async def submit(self) -> str:
        """Start the job and return its id with the provider (a pid, a request id)."""
        ...

    async def poll(self) -> JobProgress:
        """Where it stands now. Raising counts as a failed read; the watch polls again."""
        ...

    async def cancel(self) -> None:
        """Stop it, as far as the provider allows."""
        ...


class JobSource:
    """An outside job as a `WatchSource`: each read polls it and returns its progress as one JSON
    line when anything changed, so a job that stops moving trips the stall timer like a quiet log.
    It closes once the job has ended."""

    def __init__(self, job: OutsideJob) -> None:
        self.job = job
        self.closed = False
        self.note = ""
        self._last: str | None = None

    async def read(self) -> str:
        progress = await self.job.poll()
        self.closed = progress.state in ENDED
        text = json.dumps(asdict(progress), sort_keys=True)
        if text == self._last:
            return ""
        self._last = text
        return text + "\n"


class JobParser:
    """`JobSource`'s lines as updates: done with its output, failed or cancelled as an error with
    its reason, anything else as progress (the state is the phase, so queued to running shows)."""

    def parse(self, text: str) -> list[Update]:
        if not text.strip():
            return []
        value = json.loads(text)
        state = str(value.get("state") or "running")
        data = {
            key: value[key] for key in ("output", "cost_usd") if value.get(key) not in (None, "")
        }
        note = str(value.get("note") or "")
        if state == "done":
            output = str(value.get("output") or "")
            return [Update("done", 1.0, text=f"Output: {output}" if output else note, data=data)]
        if state in ENDED:
            reason = str(value.get("error") or f"The job was {state}.")
            return [Update("error", text=reason, data=data)]
        return [
            Update(
                "progress",
                fraction=value.get("fraction"),
                eta_seconds=value.get("eta_seconds"),
                text=note,
                phase=state,
                data=data,
            )
        ]


class OffloadRunner:
    """Submits outside jobs and watches them with a `WatchRunner` (module doc)."""

    def __init__(self, watches: WatchRunner | None = None) -> None:
        self.watches = watches or WatchRunner()
        self._jobs: dict[str, OutsideJob] = {}

    async def start(
        self,
        thread_id: str,
        job: OutsideJob,
        *,
        label: str,
        poll_seconds: float = 15.0,
        stall_seconds: float = 300.0,
        timeout_seconds: float | None = None,
        bus: ev.EventBus | None = None,
        on_beat: Beat | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> str:
        """Submit the job, start watching it, and return the watch id. A submit that fails raises,
        so the caller can say so at once."""
        job_id = await job.submit()
        return self.attach(
            thread_id,
            job,
            job_id=job_id,
            label=label,
            poll_seconds=poll_seconds,
            stall_seconds=stall_seconds,
            timeout_seconds=timeout_seconds,
            bus=bus,
            on_beat=on_beat,
            meta=meta,
        )

    def attach(
        self,
        thread_id: str,
        job: OutsideJob,
        *,
        job_id: str,
        label: str,
        poll_seconds: float = 15.0,
        stall_seconds: float = 300.0,
        timeout_seconds: float | None = None,
        bus: ev.EventBus | None = None,
        on_beat: Beat | None = None,
        meta: Mapping[str, Any] | None = None,
        watch_id: str | None = None,
    ) -> str:
        """Watch a job that is already running (submitted earlier, or before a restart), under
        `watch_id` when given. Returns the watch id."""
        for known in [w for w in self._jobs if self.watches.get(w) is None]:
            del self._jobs[known]
        watch_id = self.watches.start(
            thread_id,
            label=label,
            source=JobSource(job),
            parser=JobParser(),
            poll_seconds=poll_seconds,
            stall_seconds=stall_seconds,
            timeout_seconds=timeout_seconds,
            bus=bus,
            on_beat=on_beat,
            meta={**(meta or {}), "job_id": job_id},
            watch_id=watch_id,
        )
        self._jobs[watch_id] = job
        return watch_id

    def job(self, watch_id: str) -> OutsideJob | None:
        return self._jobs.get(watch_id)

    async def cancel(self, watch_id: str) -> bool:
        """Stop watching, and stop the job unless it already finished. False when there is no
        such job."""
        job = self._jobs.get(watch_id)
        if job is None:
            return False
        record = self.watches.get(watch_id)
        self.watches.cancel(watch_id)
        if record is None or record.status not in ("done", "error"):
            await job.cancel()
        return True

    def list(self, thread_id: str) -> builtins.list[WatchRecord]:
        return [r for r in self.watches.list(thread_id) if r.id in self._jobs]


# -- a command detached in the sandbox ---------------------------------------------------------
