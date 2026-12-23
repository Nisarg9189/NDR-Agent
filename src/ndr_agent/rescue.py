"""One shipment's rescue: the first message, each customer turn, the reminder and the hand-over.

The conversation store is the record. The lead is given the whole history on every turn and keeps
nothing of its own, so ops messages and reminders are part of what it reads.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage

from ndr_agent.adapters.channel import Channel
from ndr_agent.adapters.conversations import Conversation, ConversationStore
from ndr_agent.adapters.tms import TmsClient, TmsError
from ndr_agent.harness import events as ev
from ndr_agent.harness.protocols import Waker, WakeTarget
from ndr_agent.lead import build_lead
from ndr_agent.middleware.model_retry import UNAVAILABLE_NOTE
from ndr_agent.redact import Span
from ndr_agent.stop import is_stop
from ndr_agent.tools.tms_tools import build_tms_tools

_LOGGER = logging.getLogger(__name__)

PENDING = ("ndr", "pending_reminder")
REMIND, HAND_OVER = "remind", "hand_over"
#: Silence before the one reminder, and after it before ops takes over.
REMINDER_AFTER = timedelta(hours=1)
#: Stands for the failed delivery, so the history the model reads starts with a user turn.
OPENING = "(The courier reported a failed delivery. Open the conversation.)"

_WHY = {
    "CUSTOMER_NOT_REACHABLE": "our courier could not reach you",
    "ADDRESS_ISSUE": "our courier could not find your address",
    "FUTURE_DELIVERY_REQUESTED": "you asked for delivery on a later day",
    "CUSTOMER_REFUSED": "the parcel was not accepted",
    "COD_NOT_READY": "the cash was not ready at the door",
}
_FIRST = (
    "Hello, this is Dellivery about your {brand} order. It was not delivered because {why}. "
    "What would you like us to do? You can reply in English, Hindi (हिंदी), Hinglish or Tamil "
    "(தமிழ்). Reply STOP to get no more messages."
)
_REMINDER = (
    "Your {brand} parcel is still waiting. Reply with a day that suits you, or STOP to get no "
    "more messages."
)
_GOODBYE = "Okay, we will not message you again."


class Rescue:
    """One per TMS key. `store` is the LangGraph store the conversations live in."""

    def __init__(
        self,
        *,
        model: BaseChatModel,
        tms: TmsClient,
        conversations: ConversationStore,
        channel: Channel,
        store: Any,
        waker: Waker,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        bus: ev.EventBus | None = None,
        redact: Callable[[str], list[Span]] | None = None,
        note: Callable[[str, str, str], None] = lambda _awb, _action, _detail: None,
    ) -> None:
        self._note = note
        self._redact = redact
        self._model = model
        self._bus = bus
        self._tms = tms
        self._conversations = conversations
        self._channel = channel
        self._store = store
        self._waker = waker
        self._clock = clock
        self._tools = build_tms_tools(tms, conversations, channel, clock=clock, note=note)
        self._locks: dict[str, asyncio.Lock] = {}

    async def start(
        self, ndr: Mapping[str, Any], *, key: str | None = None
    ) -> tuple[Conversation, list[str]]:
        """Open a conversation for an NDR and send the first message."""
        customer = ndr.get("customer") or {}
        conversation = await self._conversations.start(
            awb=str(ndr["awb"]),
            phone=str(customer.get("phone", "")),
            brand=str(ndr.get("brand", "")),
            reason_code=str(ndr.get("reason_code", "")),
            language=str(customer.get("preferred_language") or ""),
            key=key,
        )
        async with self._lock(conversation.id):
            if not await self._conversations.messages(conversation.id):
                why = _WHY.get(conversation.reason_code, "the delivery did not go through")
                text = _FIRST.format(brand=conversation.brand or "online", why=why)
                if await self._channel.send(conversation.id, text):
                    self._note(conversation.awb, "customer_contacted", conversation.reason_code)
                    await self._schedule(conversation.id, REMIND)
            return conversation, await self._sent_after(conversation.id, 0)

    async def reply(self, conversation_id: str, text: str) -> list[str]:
        """Take one customer message and return what was sent back, once every action is done."""
        async with self._lock(conversation_id):
            conversation = await self._conversations.get(conversation_id)
            received = await self._conversations.add(conversation_id, "customer", text)
            await self._cancel(conversation_id)
            if await self._conversations.is_opted_out(conversation_id):
                return []
            if is_stop(text):
                await self._stop(conversation)
            elif conversation.status == "open":
                await self._answer(conversation)
            return await self._sent_after(conversation_id, received.seq)

    async def due(self, conversation_id: str, kind: str) -> None:
        """The waker's delivery: one reminder, then the conversation goes to ops."""
        async with self._lock(conversation_id):
            conversation = await self._conversations.get(conversation_id)
            if conversation.status != "open":
                return
            if kind == REMIND:
                text = _REMINDER.format(brand=conversation.brand or "online")
                if await self._channel.send(conversation_id, text):
                    self._note(conversation.awb, "reminder_sent", "")
                    await self._schedule(conversation_id, HAND_OVER)
            else:
                await self._conversations.update(conversation_id, status="human")
                self._note(conversation.awb, "handed_to_ops", "no reply")

    async def _stop(self, conversation: Conversation) -> None:
        """Say goodbye once, then opt out. Our own list first: it holds if the TMS is down."""
        await self._channel.send(conversation.id, _GOODBYE)
        await self._conversations.opt_out(conversation.id)
        await self._conversations.update(conversation.id, status="closed")
        self._note(conversation.awb, "opted_out", "STOP")
        write = self._tms.opt_out(conversation.awb)
        try:
            await write.submit()
            while (progress := await write.poll()).state == "running":
                pass
            self._note(conversation.awb, "tms.optout", progress.state)
        except TmsError as error:
            self._note(conversation.awb, "tms.optout", "not confirmed")
            _LOGGER.warning("[rescue] TMS opt-out not recorded: %s", type(error).__name__)

    async def _answer(self, conversation: Conversation) -> None:
        try:
            ndr = await self._tms.ndr(conversation.awb) or {}
            history = [HumanMessage(OPENING)]
            for message in await self._conversations.messages(conversation.id):
                kind = HumanMessage if message.sender == "customer" else AIMessage
                history.append(kind(message.text))
            lead = build_lead(
                self._model,
                self._tools,
                ndr,
                clock=self._clock,
                bus=self._bus,
                redact=self._redact,
            )
            result = await lead.ainvoke(
                {"messages": history}, config={"configurable": {"thread_id": conversation.id}}
            )
        except Exception as error:  # noqa: BLE001 - the customer still gets an answer
            _LOGGER.warning("[rescue] turn failed: %s", type(error).__name__)
            await self._hand_over(conversation.id, UNAVAILABLE_NOTE)
            return
        last = result["messages"][-1]
        answer = last.text.strip() if isinstance(last, AIMessage) else ""
        if last.response_metadata.get("partial"):
            await self._hand_over(conversation.id, answer)
        elif answer:
            await self._channel.send(conversation.id, answer)
        else:
            await self._hand_over(conversation.id, UNAVAILABLE_NOTE)

    async def _hand_over(self, conversation_id: str, note: str) -> None:
        await self._channel.send(conversation_id, note)
        conversation = await self._conversations.get(conversation_id)
        if conversation.status == "open":
            await self._conversations.update(conversation_id, status="human")
            self._note(conversation.awb, "handed_to_ops", "the agent could not finish")

    async def _sent_after(self, conversation_id: str, seq: int) -> list[str]:
        messages = await self._conversations.messages(conversation_id, after=seq)
        return [m.text for m in messages if m.sender == "agent"]

    async def _schedule(self, conversation_id: str, kind: str) -> None:
        schedule_id = await self._waker.schedule(
            WakeTarget(conversation_id), self._clock() + REMINDER_AFTER, kind
        )
        await self._store.aput(PENDING, conversation_id, {"id": schedule_id})

    async def _cancel(self, conversation_id: str) -> None:
        item = await self._store.aget(PENDING, conversation_id)
        if item is not None:
            await self._waker.cancel(item.value["id"])
            await self._store.adelete(PENDING, conversation_id)

    def _lock(self, conversation_id: str) -> asyncio.Lock:
        return self._locks.setdefault(conversation_id, asyncio.Lock())
