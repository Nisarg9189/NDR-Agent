"""The TMS actions the model may take, each guarded in code.

The shipment comes from the conversation (the run's `thread_id`), never from the model, so a
customer cannot talk the agent into changing someone else's parcel. Every tool answers in short
text, and "DONE" means the TMS shows the change. Refusals and failures come back as text too.

Code cannot tell whether the customer confirmed a choice: that rule is in the tool descriptions.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, StructuredTool

from ndr_agent.adapters.channel import Channel
from ndr_agent.adapters.conversations import Conversation, ConversationStore
from ndr_agent.adapters.tms import TmsClient, TmsError
from ndr_agent.adapters.write_job import ConfirmedWrite

IST = ZoneInfo("Asia/Kolkata")
DAYS_AHEAD = 3
PINCODE = re.compile(r"[1-9]\d{5}")
NOT_OURS = "REFUSED: this conversation is no longer yours to act on. Say nothing more."
NOT_CONFIRMED = (
    "NOT CONFIRMED: the TMS has not shown this change. Do not tell the customer it is done; say "
    "our team will confirm it."
)


class _Refused(Exception):
    """A check failed; the message is for the model."""


def build_tms_tools(
    tms: TmsClient,
    conversations: ConversationStore,
    channel: Channel,
    *,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    note: Callable[[str, str, str], None] = lambda _awb, _action, _detail: None,
) -> list[BaseTool]:
    """`note(awb, action, outcome)` hears of every write and hand-over, for the timeline."""
    #: One write at a time per shipment: the model may call two tools at once.
    locks: dict[str, asyncio.Lock] = {}

    async def current(runtime: ToolRuntime) -> Conversation:
        conversation_id = (runtime.config.get("configurable") or {}).get("thread_id", "")
        try:
            conversation = await conversations.get(conversation_id)
        except KeyError:
            raise _Refused(NOT_OURS) from None
        if conversation.status != "open" or await conversations.is_opted_out(conversation_id):
            raise _Refused(NOT_OURS)
        return conversation

    async def run(write: ConfirmedWrite, done: str) -> str:
        result = await attempt(write, done)
        awb, action = write.key.split(":")[:2]
        note(awb, f"tms.{action}", result)
        return result

    async def attempt(write: ConfirmedWrite, done: str) -> str:
        try:
            await write.submit()
            while (progress := await write.poll()).state == "running":
                pass
        except TmsError:
            return NOT_CONFIRMED
        if progress.state == "done":
            return f"DONE: {done}"
        if progress.error.startswith("Not confirmed"):
            return NOT_CONFIRMED
        return f"REFUSED by the TMS: {progress.error}."

    def lock(awb: str) -> asyncio.Lock:
        return locks.setdefault(awb, asyncio.Lock())

    async def serviceable(pincode: str) -> None:
        if not PINCODE.fullmatch(pincode):
            raise _Refused("REFUSED: a pincode is six digits. Ask the customer for it again.")
        answer = await tms.pincode(pincode)
        if not (answer.get("valid") and answer.get("serviceable")):
            raise _Refused(f"REFUSED: we do not deliver to pincode {pincode}. Ask for another.")

    async def check_pincode(pincode: str, runtime: ToolRuntime) -> str:
        """Whether we deliver to a pincode. Use it as soon as the customer gives one."""
        try:
            await current(runtime)
            await serviceable(pincode)
        except _Refused as refusal:
            return str(refusal)
        except TmsError:
            return "The pincode could not be checked just now."
        return f"DONE: we deliver to {pincode}."

    async def reschedule(
        date_iso: str,
        slot: Literal["morning", "afternoon", "evening"],
        runtime: ToolRuntime,
    ) -> str:
        """Book a new delivery attempt, after the customer confirmed both the day and the slot.
        date_iso is YYYY-MM-DD: today to 3 days ahead in India, never a Sunday."""
        try:
            conversation = await current(runtime)
            today = clock().astimezone(IST).date()
            try:
                day = date.fromisoformat(date_iso)
            except ValueError:
                raise _Refused("REFUSED: write the date as YYYY-MM-DD.") from None
            if not today <= day <= today + timedelta(days=DAYS_AHEAD) or day.weekday() == 6:
                raise _Refused(
                    f"REFUSED: offer a day from {today} to "
                    f"{today + timedelta(days=DAYS_AHEAD)}, not a Sunday."
                )
        except _Refused as refusal:
            return str(refusal)
        async with lock(conversation.awb):
            return await run(
                tms.reschedule(conversation.awb, day.isoformat(), slot),
                f"delivery booked for {day} in the {slot}.",
            )

    async def save_address(awb: str, line1: str, city: str, pincode: str, landmark: str) -> str:
        await serviceable(pincode)
        return await run(
            tms.update_address(awb, line1=line1, city=city, pincode=pincode, landmark=landmark),
            "the address is updated.",
        )

    async def update_address(
        line1: str, city: str, pincode: str, runtime: ToolRuntime, landmark: str = ""
    ) -> str:
        """Replace the delivery address, after you read it back and the customer confirmed it."""
        try:
            conversation = await current(runtime)
            if not line1.strip() or not city.strip():
                raise _Refused("REFUSED: ask for the house or street and the city.")
            async with lock(conversation.awb):
                return await save_address(
                    conversation.awb, line1.strip(), city.strip(), pincode, landmark.strip()
                )
        except _Refused as refusal:
            return str(refusal)
        except TmsError:
            return NOT_CONFIRMED

    async def add_landmark(landmark: str, runtime: ToolRuntime) -> str:
        """Add a landmark that helps the courier find the address already on the order."""
        try:
            conversation = await current(runtime)
            if not landmark.strip():
                raise _Refused("REFUSED: ask the customer for the landmark.")
            async with lock(conversation.awb):
                address = (await tms.shipment(conversation.awb))["address"]
                return await save_address(
                    conversation.awb,
                    address["line1"],
                    address["city"],
                    address["pincode"],
                    landmark.strip(),
                )
        except _Refused as refusal:
            return str(refusal)
        except TmsError:
            return NOT_CONFIRMED

    async def switch_to_prepaid(runtime: ToolRuntime) -> str:
        """Move a cash-on-delivery order to online payment, when the customer asks or agrees.
        The customer is sent a payment link."""
        try:
            conversation = await current(runtime)
        except _Refused as refusal:
            return str(refusal)
        async with lock(conversation.awb):
            return await run(
                tms.switch_to_prepaid(conversation.awb), "a payment link is on its way."
            )

    async def confirm_return(reason: str, runtime: ToolRuntime) -> str:
        """Send the parcel back to the seller. Only when the customer clearly refuses it, or still
        says they did not order it after you asked once more. This ends the delivery."""
        try:
            conversation = await current(runtime)
        except _Refused as refusal:
            return str(refusal)
        async with lock(conversation.awb):
            return await run(
                tms.confirm_rto(conversation.awb, reason), "the parcel will be returned."
            )

    async def stop_messaging(goodbye: str, runtime: ToolRuntime) -> str:
        """The customer wants no more messages (STOP, in any words or language). goodbye is one
        short line in their language; it is the last message they get."""
        try:
            conversation = await current(runtime)
        except _Refused as refusal:
            return str(refusal)
        async with lock(conversation.awb):
            await channel.send(conversation.id, goodbye)
            # Our own list first: it holds even if the TMS cannot be reached.
            await conversations.opt_out(conversation.id)
            await conversations.update(conversation.id, status="closed")
            result = await run(tms.opt_out(conversation.awb), "the customer is opted out.")
        return f"{result} Say nothing more."

    async def hand_to_ops(message: str, runtime: ToolRuntime) -> str:
        """Pass the conversation to a person: the customer is abusive, asks for one, or you cannot
        help. message is one polite line in their language saying a team member will help."""
        try:
            conversation = await current(runtime)
        except _Refused as refusal:
            return str(refusal)
        await channel.send(conversation.id, message)
        await conversations.update(conversation.id, status="human")
        note(conversation.awb, "handed_to_ops", "asked for in the chat")
        return "DONE: a person will take over. Say nothing more."

    return [
        StructuredTool.from_function(coroutine=function, name=function.__name__)
        for function in (
            check_pincode,
            reschedule,
            update_address,
            add_landmark,
            switch_to_prepaid,
            confirm_return,
            stop_messaging,
            hand_to_ops,
        )
    ]
