"""The TMS actions the model may take, each guarded in code.

The shipment comes from the conversation (the run's `thread_id`), never from the model, so a
customer cannot talk the agent into changing someone else's parcel. Every tool answers in short
text, and "DONE" means the TMS shows the change. Refusals and failures come back as text too.

A new delivery is saved only once its day and slot were read back and answered (`readback.py`). For
the other actions, waiting for a yes is a rule in the tool descriptions.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Annotated, Literal

from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import Field

from ndr_agent.adapters.channel import Channel
from ndr_agent.adapters.conversations import Conversation, ConversationStore
from ndr_agent.adapters.tms import TmsClient, TmsError
from ndr_agent.changes import PINCODE, Refused, ShipmentChanges, said_near
from ndr_agent.readback import was_read_back

#: What the model passes when the customer says the pincode has not changed. It is not told the old
#: one.
SAME = "same"
NOT_OURS = "REFUSED: this conversation is no longer yours to act on. Say nothing more."
HandOver = Literal["asked", "upset", "cannot_help"]
#: What the timeline says of each.
HANDED_OVER: dict[HandOver, str] = {
    "asked": "asked for in the chat",
    "upset": "the customer was upset",
    "cannot_help": "the agent could not help",
}


def _digits(text: str) -> str:
    """`text` with the digits of any script as 0-9."""
    return "".join(str(unicodedata.digit(c)) if c.isdigit() else c for c in text)


def gave_pincode(text: str, pincode: str) -> bool:
    """Whether the customer wrote this pincode, also as "400 050" or in Devanagari digits."""
    spaced = r"[\s-]*".join(pincode)
    return re.search(rf"(?<!\d){spaced}(?!\d)", _digits(text)) is not None


def build_tms_tools(
    tms: TmsClient,
    conversations: ConversationStore,
    channel: Channel,
    *,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    note: Callable[[str, str, str], None] = lambda _awb, _action, _detail: None,
    changes: ShipmentChanges | None = None,
) -> list[BaseTool]:
    """`note(awb, action, outcome)` hears of every write and hand-over, for the timeline.
    `changes` is shared with whoever else changes these shipments."""
    changes = changes or ShipmentChanges(tms, clock=clock, note=note)

    async def current(runtime: ToolRuntime) -> Conversation:
        conversation_id = (runtime.config.get("configurable") or {}).get("thread_id", "")
        try:
            conversation = await conversations.get(conversation_id)
        except KeyError:
            raise Refused(NOT_OURS) from None
        if conversation.status != "open" or await conversations.is_opted_out(conversation_id):
            raise Refused(NOT_OURS)
        return conversation

    async def given(conversation: Conversation, pincode: str) -> str:
        """The pincode as six digits, once the customer has given it. The model has made one up."""
        if pincode.strip().lower() == SAME:
            return str((await tms.shipment(conversation.awb))["address"]["pincode"])
        code = re.sub(r"[\s-]", "", _digits(pincode))
        if not PINCODE.fullmatch(code):
            raise Refused("REFUSED: a pincode is six digits. Ask the customer for it again.")
        said = await conversations.messages(conversation.id)
        if not any(m.sender == "customer" and gave_pincode(m.text, code) for m in said):
            raise Refused(
                "REFUSED: the customer has not given this pincode. Never guess one. Ask for the "
                "six digits of the pincode of the new address."
            )
        return code

    async def check_pincode(pincode: str, runtime: ToolRuntime) -> str:
        """Whether we deliver to a pincode the customer wrote. Use it as soon as they give one, and
        never before. "same" checks the order's own, if they say the pincode has not changed."""
        try:
            pincode = await given(await current(runtime), pincode)
            await changes.serviceable(pincode)
        except Refused as refusal:
            return str(refusal)
        except TmsError:
            return "The pincode could not be checked just now."
        return f"DONE: we deliver to {pincode}."

    async def reschedule(
        date_iso: str,
        slot: Literal["morning", "afternoon", "evening"],
        runtime: ToolRuntime,
    ) -> str:
        """Reschedule the delivery, only after you read the day and the slot back and the customer
        said yes in a later message. Naming a day and slot is a request, not that yes.
        date_iso is YYYY-MM-DD: today to 3 days ahead in India, never a Sunday."""
        try:
            conversation = await current(runtime)
            day = changes.day(date_iso, slot)
            if not was_read_back(
                await conversations.messages(conversation.id), day, slot, changes.today()
            ):
                raise Refused(
                    f"REFUSED: not confirmed yet, and nothing is saved. Ask the customer whether to "
                    f"reschedule to {day:%A %Y-%m-%d} in the {slot}, and call this after they say "
                    "yes."
                )
        except Refused as refusal:
            return str(refusal)
        async with changes.lock(conversation.awb):
            return await changes.reschedule(conversation.awb, day, slot)

    async def update_address(
        line1: Annotated[str, Field(description="House or flat, and street or area. No landmark.")],
        city: Annotated[str, Field(description="City, in English letters.")],
        pincode: Annotated[
            str,
            Field(
                description="The six digits the customer wrote, or 'same' if they said the pincode "
                "has not changed. Never a guess."
            ),
        ],
        runtime: ToolRuntime,
        landmark: Annotated[
            str,
            Field(
                description="A place to find the address by, such as 'SBI ATM', without the word "
                "for 'near' in any language. Empty if they named none."
            ),
        ] = "",
    ) -> str:
        """Replace the delivery address, after you read it back and the customer confirmed it.
        line1 is the house or flat and the street or area only. A place the customer gives to find
        it by ("near the SBI ATM", "Shivaji Park ke paas") goes in landmark, without "near", and is
        left out of line1."""
        try:
            conversation = await current(runtime)
            if not line1.strip() or not city.strip():
                raise Refused("REFUSED: ask for the house or street and the city.")
            pincode = await given(conversation, pincode)
            messages = await conversations.messages(conversation.id)
            said = [m.text for m in messages if m.sender == "customer"]
            line1, landmark = said_near(line1.strip(), landmark.strip(), said)
            async with changes.lock(conversation.awb):
                return await changes.address(
                    conversation.awb, line1, city.strip(), pincode, landmark
                )
        except Refused as refusal:
            return str(refusal)
        except TmsError:
            return changes.unsure(conversation.awb, "address")

    async def add_landmark(landmark: str, runtime: ToolRuntime) -> str:
        """Add a landmark that helps the courier find the address already on the order."""
        try:
            conversation = await current(runtime)
            if not landmark.strip():
                raise Refused("REFUSED: ask the customer for the landmark.")
            async with changes.lock(conversation.awb):
                return await changes.landmark(conversation.awb, landmark.strip())
        except Refused as refusal:
            return str(refusal)
        except TmsError:
            return changes.unsure(conversation.awb, "address")

    async def switch_to_prepaid(runtime: ToolRuntime) -> str:
        """Move a cash-on-delivery order to online payment and send the customer a payment link.
        Only after they say yes to switching. Asking whether they can pay online is not a yes:
        answer, and ask if you should switch."""
        try:
            conversation = await current(runtime)
        except Refused as refusal:
            return str(refusal)
        async with changes.lock(conversation.awb):
            return await changes.prepaid(conversation.awb)

    async def confirm_return(reason: str, runtime: ToolRuntime) -> str:
        """Send the parcel back to the seller. This ends the delivery, so first ask the customer
        whether to return it, and call this only after they say yes in a later message. A
        condition or bargaining ("give a discount and I will take it") is not a refusal."""
        try:
            conversation = await current(runtime)
            said = await conversations.messages(conversation.id)
            # Their first message cannot be both the refusal and the yes to being asked.
            if sum(message.sender == "customer" for message in said) < 2:
                raise Refused(
                    "REFUSED: not confirmed yet. Ask whether to return the parcel, and call this "
                    "after they say yes."
                )
        except Refused as refusal:
            return str(refusal)
        async with changes.lock(conversation.awb):
            return await changes.give_back(conversation.awb, reason)

    async def stop_messaging(goodbye: str, runtime: ToolRuntime) -> str:
        """The customer asks for no more messages: STOP, or clearly to stop messaging or calling
        them, in any language. An insult, or "leave me alone" said in anger (परेशान मत करो), is
        not that: use customer_upset. goodbye is one short line in their language; it is the last
        message they get."""
        try:
            conversation = await current(runtime)
        except Refused as refusal:
            return str(refusal)
        async with changes.lock(conversation.awb):
            await channel.send(conversation.id, goodbye)
            # Our own list first: it holds even if the TMS cannot be reached.
            await conversations.opt_out(conversation.id)
            await conversations.update(conversation.id, status="closed")
            note(conversation.awb, "opted_out", "asked in the chat")
            result = await changes.opt_out(conversation.awb)
        return f"{result} Say nothing more."

    async def cancel_unsaved_change(runtime: ToolRuntime) -> str:
        """Only after a tool answered NOT CONFIRMED: the customer takes back what they had agreed
        to, before it was saved. Not needed when they choose something else instead."""
        try:
            conversation = await current(runtime)
        except Refused as refusal:
            return str(refusal)
        async with changes.lock(conversation.awb):
            if changes.later and await changes.later.drop(conversation.id):
                return "DONE: that change will not be saved. Ask what they would like instead."
        return "REFUSED: no change is waiting to be saved."

    async def customer_upset(runtime: ToolRuntime) -> str:
        """The customer is abusive or angry at being contacted. Call this before you answer them,
        and do as it says."""
        try:
            conversation = await current(runtime)
        except Refused as refusal:
            return str(refusal)
        if conversation.upset:
            return 'They were offered a person before. Call hand_to_ops now, with why "upset".'
        await conversations.update(conversation.id, upset=True)
        note(conversation.awb, "customer_upset", "")
        return (
            "DONE: noted. Answer with one short line in their language: say sorry for the trouble, "
            "and that they can tell you here if they want to talk to our team. Do not argue, do "
            "not ask about the delivery, and do not say that anyone will contact them."
        )

    async def hand_to_ops(message: str, why: HandOver, runtime: ToolRuntime) -> str:
        """Pass the conversation to a person. why is "asked" if the customer asks for a person or
        accepts the offer of one, "upset" if they are abusive again after customer_upset, or
        "cannot_help". message is one polite line in their language saying a team member will
        help."""
        try:
            conversation = await current(runtime)
            if why == "upset" and not conversation.upset:
                raise Refused("REFUSED: call customer_upset first, and do as it says.")
        except Refused as refusal:
            return str(refusal)
        await channel.send(conversation.id, message)
        await conversations.update(conversation.id, status="human")
        note(conversation.awb, "handed_to_ops", HANDED_OVER[why])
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
            cancel_unsaved_change,
            stop_messaging,
            customer_upset,
            hand_to_ops,
        )
    ]
