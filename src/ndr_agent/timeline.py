"""What happened to each shipment, kept in the harness `EventLog` under its AWB.

Actions only: what was said is already in the conversation store. Details are short codes and TMS
outcomes, never anything the customer wrote.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from typing import Any

from ndr_agent.adapters.conversations import Conversation
from ndr_agent.harness import events as ev

#: A rescue's own namespace, apart from the usage events kept per conversation.
_PREFIX = "awb:"


class Timeline:
    def __init__(self, bus: ev.EventBus, store: Any) -> None:
        self._bus = bus
        self._log = ev.EventLog(store)
        self._changes: Counter[str] = Counter()
        bus.subscribe(self._on_event)

    def version(self, awb: str) -> int:
        """Changes with the shipment's timeline."""
        return self._changes[awb]

    async def of(self, conversation: Conversation) -> list[ev.Event]:
        """One conversation's part: the timeline belongs to the shipment, which may have several."""
        started = datetime.fromisoformat(conversation.created_at).timestamp()
        replaced = conversation.replaced_at
        ended = datetime.fromisoformat(replaced).timestamp() if replaced else float("inf")
        return [e for e in await self.read(conversation.awb) if started <= e.at < ended]

    async def forget(self, conversation: Conversation) -> None:
        for event in await self.of(conversation):
            await self._log.delete(event)
        self._changes[conversation.awb] += 1

    def note(self, awb: str, action: str, detail: str = "") -> None:
        self._bus.publish(ev.Event(ev.SHIPMENT_ACTION, awb, "rescue", label=action, text=detail))

    async def read(self, awb: str) -> list[ev.Event]:
        await self._bus.drain()
        return await self._log.read(_PREFIX + awb)

    async def _on_event(self, event: ev.Event) -> None:
        if event.kind not in (ev.SHIPMENT_ACTION, ev.NDR_RECEIVED):
            return
        label = event.label if event.kind == ev.SHIPMENT_ACTION else "ndr_received"
        detail = (
            event.text if event.kind == ev.SHIPMENT_ACTION else str(event.data.get("reason_code"))
        )
        await self._log.append(
            ev.Event(
                event.kind,
                _PREFIX + event.thread_id,
                event.source,
                label=label,
                text=detail,
                at=event.at,
                id=event.id,
            )
        )
        self._changes[event.thread_id] += 1
