"""Changes the TMS could not save, tried again until it can.

A change the customer agreed to is kept in the store and tried by the harness `Waker`, whose timers
survive a restart. Every try reads the shipment first, so a write that did land is not made twice.
A person sees the chat as "Needs you" all the while: this helps them, it does not replace them.

It is given up once it may no longer be what the customer wants: a newer choice replaced it, they
took it back, a person went on with the chat, its slot is over, or it took too long.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any

from ndr_agent.adapters.conversations import ConversationStore
from ndr_agent.harness.protocols import Waker, WakeTarget

UNSAVED = ("ndr", "unsaved")
#: What the waker is told, beside the reminders' own kinds.
SAVE = "save"
#: Minutes before each try; the last one repeats.
WAITS = (1, 2, 5, 10, 15)
KEEP_TRYING = timedelta(hours=24)
OPT_OUT = "opt_out"
#: Changes that a newer one makes pointless. A return replaces them all.
_REPLACED_BY = {
    "reschedule": {"reschedule", "return"},
    "address": {"address", "landmark", "return"},
    "landmark": {"landmark", "return"},
    "prepaid": {"prepaid", "return"},
    "return": {"reschedule", "address", "landmark", "prepaid", "return"},
    OPT_OUT: {OPT_OUT},
}


@dataclass(frozen=True)
class Plan:
    """One change: what `ShipmentChanges` needs to make it again."""

    action: str
    args: dict[str, str] = field(default_factory=dict)
    #: Made by a person in the console.
    team: bool = False
    #: The chat's last message when it was made.
    seq: int = 0


@dataclass(frozen=True)
class Unsaved:
    """What one chat is still waiting for. `key` says which TMS key it is for, not the key."""

    plans: tuple[Plan, ...]
    since: str
    key: str
    tries: int = 0
    timer: str = ""


class LaterSaves:
    def __init__(
        self,
        store: Any,
        waker: Waker,
        conversations: ConversationStore,
        *,
        clock: Callable[[], datetime],
        note: Callable[[str, str, str], None],
        key: str,
    ) -> None:
        self._store = store
        self._waker = waker
        self._conversations = conversations
        self._clock = clock
        self._note = note
        self._key = key

    async def get(self, conversation_id: str) -> Unsaved | None:
        item = await self._store.aget(UNSAVED, conversation_id)
        if item is None:
            return None
        return Unsaved(**item.value | {"plans": tuple(Plan(**p) for p in item.value["plans"])})

    async def keep(self, awb: str, plan: Plan) -> bool:
        """Try this again later. False if no chat is open for the shipment."""
        if (found := await self._conversations.current(awb)) is None:
            return False
        conversation = found[0]
        said = await self._conversations.messages(conversation.id)
        await self.replaced(awb, plan)
        old = await self.get(conversation.id)
        plans = (*(old.plans if old else ()), replace(plan, seq=said[-1].seq if said else 0))
        await self._wait(
            conversation.id,
            Unsaved(plans, self._clock().isoformat(), self._key, timer=old.timer if old else ""),
        )
        self._note(awb, "save_later", "")
        return True

    async def replaced(self, awb: str, plan: Plan) -> None:
        """`plan` is the customer's newer choice: forget what it replaces."""
        if (found := await self._conversations.current(awb)) is not None:
            await self._drop(found[0].id, _REPLACED_BY[plan.action], instead_of=plan.action)

    async def drop(self, conversation_id: str) -> bool:
        """Nobody wants these any more. An opt-out always goes through."""
        return await self._drop(conversation_id, _REPLACED_BY["return"])

    async def forget(self, conversation_id: str) -> None:
        """The chat is deleted."""
        if (unsaved := await self.get(conversation_id)) is not None:
            await self._waker.cancel(unsaved.timer)
            await self._store.adelete(UNSAVED, conversation_id)

    async def again(self, conversation_id: str, unsaved: Unsaved) -> None:
        """It failed once more."""
        await self._wait(conversation_id, replace(unsaved, tries=unsaved.tries + 1))

    async def settle(self, conversation_id: str, plan: Plan) -> None:
        """Saved, or given up."""
        await self._put(conversation_id, lambda p: p != plan)

    def expired(self, unsaved: Unsaved) -> bool:
        return self._clock() - datetime.fromisoformat(unsaved.since) >= KEEP_TRYING

    def ours(self, unsaved: Unsaved) -> bool:
        """After a restart a chat is served with the app's own key, which may be another one."""
        return unsaved.key == self._key

    async def _drop(self, conversation_id: str, actions: set[str], instead_of: str = "") -> bool:
        """`instead_of` has its own line in the timeline, which covers a change of the same kind."""
        if (unsaved := await self.get(conversation_id)) is None:
            return False
        gone = [plan for plan in unsaved.plans if plan.action in actions]
        await self._put(conversation_id, lambda plan: plan not in gone)
        awb = (await self._conversations.get(conversation_id)).awb
        for plan in gone:
            address = {plan.action, instead_of} <= {"address", "landmark"}
            if plan.action != instead_of and not address:
                self._note(awb, "save_dropped", plan.action)
        return bool(gone)

    async def _put(self, conversation_id: str, keep: Callable[[Plan], bool]) -> None:
        if (unsaved := await self.get(conversation_id)) is None:
            return
        plans = tuple(filter(keep, unsaved.plans))
        if not plans:
            await self.forget(conversation_id)
        else:
            unsaved = replace(unsaved, plans=plans)
            await self._store.aput(UNSAVED, conversation_id, asdict(unsaved))

    async def _wait(self, conversation_id: str, unsaved: Unsaved) -> None:
        if unsaved.timer:
            await self._waker.cancel(unsaved.timer)
        minutes = WAITS[min(unsaved.tries, len(WAITS) - 1)]
        timer = await self._waker.schedule(
            WakeTarget(conversation_id), self._clock() + timedelta(minutes=minutes), SAVE
        )
        await self._store.aput(UNSAVED, conversation_id, asdict(replace(unsaved, timer=timer)))
