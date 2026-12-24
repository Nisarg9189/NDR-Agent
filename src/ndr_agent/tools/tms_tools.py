"""The TMS actions the model may take, each guarded in code.

The shipment comes from the conversation (the run's `thread_id`), never from the model, so a
customer cannot talk the agent into changing someone else's parcel. Every tool answers in short
text, and "DONE" means the TMS shows the change. Refusals and failures come back as text too.

A new delivery is saved only once its day and slot were read back and answered (`readback.py`). For
the other actions, waiting for a yes is a rule in the tool descriptions.
"""

from __future__ import annotations

import asyncio
import re
import unicodedata
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Annotated, Literal
from zoneinfo import ZoneInfo

from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import Field

from ndr_agent.adapters.channel import Channel
from ndr_agent.adapters.conversations import Conversation, ConversationStore
from ndr_agent.adapters.tms import ShipmentWrite, TmsClient, TmsError
from ndr_agent.readback import was_read_back
from ndr_agent.redact import CITIES, city_at_end

IST = ZoneInfo("Asia/Kolkata")
DAYS_AHEAD = 3
PINCODE = re.compile(r"[1-9]\d{5}")
#: What the model passes when the customer says the pincode has not changed. It is not told the old
#: one.
SAME = "same"
#: A pincode, or a mistyped one. House and sector numbers are shorter.
LONG_NUMBER = re.compile(r"\d{5,}")
#: What a customer wrote around a landmark, which masking can leave on the wrong side of it.
_LABEL = r"(?:landmark|लैंडमार्क|லேண்ட்மார்க்)"
LEFT_LABEL = re.compile(
    rf"[\s,]+(?:{_LABEL}|near|ke paas|ke saamne|के पास|के सामने|அருகில்)[\s,.:-]*$", re.IGNORECASE
)
_LANDMARK_INSIDE = re.compile(rf"[\s,]+{_LABEL}[\s:]+([^,]+)$", re.IGNORECASE)
_LABEL_FIRST = re.compile(rf"^(?:{_LABEL}|near)[\s:]+", re.IGNORECASE)
#: A mistyped pincode, as the last part of the line.
_PIN_AT_END = re.compile(r",\s*(?:pin\s*(?:code)?\s*)?\d{5,6}$", re.IGNORECASE)


NOT_OURS = "REFUSED: this conversation is no longer yours to act on. Say nothing more."
NOT_CONFIRMED = (
    "NOT CONFIRMED: the TMS has not shown this change. Do not tell the customer it is done; say "
    "our team will confirm it."
)


#: Shipment statuses after which nothing may be changed. The sandbox never reports DELIVERED; it is
#: what a real TMS is assumed to say.
FINISHED = {
    "DELIVERED": "this parcel is already delivered",
    "RTO_CONFIRMED": "this parcel is already going back to the seller",
}


class _Refused(Exception):
    """A check failed; the message is for the model."""


def _digits(text: str) -> str:
    """`text` with the digits of any script as 0-9."""
    return "".join(str(unicodedata.digit(c)) if c.isdigit() else c for c in text)


def gave_pincode(text: str, pincode: str) -> bool:
    """Whether the customer wrote this pincode, also as "400 050" or in Devanagari digits."""
    spaced = r"[\s-]*".join(pincode)
    return re.search(rf"(?<!\d){spaced}(?!\d)", _digits(text)) is not None


def tidy_address(line1: str, landmark: str) -> tuple[str, str]:
    """The landmark in its own field, without the words around it, and no pincode in the line.

    The LLM sees placeholders, so it cannot always do this itself."""
    line1 = _PIN_AT_END.sub("", line1)
    if inside := _LANDMARK_INSIDE.search(line1):
        line1 = line1[: inside.start()]
        landmark = f"{inside[1]} {landmark}" if landmark not in inside[1] else inside[1]
    return LEFT_LABEL.sub("", line1), _LABEL_FIRST.sub("", landmark)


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

    async def run(write: ShipmentWrite, done: str, *, always: bool = False) -> str:
        """`always` sends the change whatever the shipment's status: an opt-out must not wait."""
        awb, action = write.key.split(":")[:2]
        result = ("" if always else await blocked(awb, write)) or await attempt(write, done)
        note(awb, f"tms.{action}", result)
        return result

    async def blocked(awb: str, write: ShipmentWrite) -> str:
        """Why the shipment can no longer be changed, or why we cannot tell; empty if it can."""
        try:
            shipment = await tms.shipment(awb)
        except TmsError:
            return NOT_CONFIRMED
        if why := FINISHED.get(str(shipment.get("status"))):
            return f"REFUSED: {why}. Tell the customer, and hand over if they disagree."
        write.start_from(shipment)
        return ""

    async def attempt(write: ShipmentWrite, done: str) -> str:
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

    def unsure(awb: str, action: str) -> str:
        """The TMS failed before the write could be tried. Noted, so the team is told."""
        note(awb, f"tms.{action}", NOT_CONFIRMED)
        return NOT_CONFIRMED

    def lock(awb: str) -> asyncio.Lock:
        return locks.setdefault(awb, asyncio.Lock())

    async def serviceable(pincode: str) -> None:
        if not PINCODE.fullmatch(pincode):
            raise _Refused("REFUSED: a pincode is six digits. Ask the customer for it again.")
        answer = await tms.pincode(pincode)
        if not (answer.get("valid") and answer.get("serviceable")):
            raise _Refused(f"REFUSED: we do not deliver to pincode {pincode}. Ask for another.")

    async def given(conversation: Conversation, pincode: str) -> str:
        """The pincode as six digits, once the customer has given it. The model has made one up."""
        if pincode.strip().lower() == SAME:
            return str((await tms.shipment(conversation.awb))["address"]["pincode"])
        code = re.sub(r"[\s-]", "", _digits(pincode))
        if not PINCODE.fullmatch(code):
            raise _Refused("REFUSED: a pincode is six digits. Ask the customer for it again.")
        said = await conversations.messages(conversation.id)
        if not any(m.sender == "customer" and gave_pincode(m.text, code) for m in said):
            raise _Refused(
                "REFUSED: the customer has not given this pincode. Never guess one. Ask for the "
                "six digits of the pincode of the new address."
            )
        return code

    async def check_pincode(pincode: str, runtime: ToolRuntime) -> str:
        """Whether we deliver to a pincode the customer wrote. Use it as soon as they give one, and
        never before. "same" checks the order's own, if they say the pincode has not changed."""
        try:
            pincode = await given(await current(runtime), pincode)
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
        """Reschedule the delivery, only after you read the day and the slot back and the customer
        said yes in a later message. Naming a day and slot is a request, not that yes.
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
            if not was_read_back(await conversations.messages(conversation.id), day, slot, today):
                raise _Refused(
                    f"REFUSED: not confirmed yet, and nothing is saved. Ask the customer whether to "
                    f"reschedule to {day:%A %Y-%m-%d} in the {slot}, and call this after they say "
                    "yes."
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
        line1, landmark = tidy_address(line1, landmark)
        line1, named = city_at_end(line1)
        city = CITIES.get(city.lower(), city)
        if named and named != city:
            raise _Refused(
                f"REFUSED: line1 ends with the city {named}, but city is {city}. Send {named} as "
                "the city if that is where the customer wants it, or ask them."
            )
        # A mistyped pincode has been filed in both of these before.
        if LONG_NUMBER.search(line1):
            raise _Refused(
                "REFUSED: line1 holds a long number, which looks like a pincode. Send line1 "
                "again without it."
            )
        if landmark and not any(character.isalpha() for character in landmark):
            raise _Refused(
                "REFUSED: a landmark is a place, not a number. Send the place the customer named, "
                "and keep it out of line1; leave landmark empty if they named none."
            )
        return await run(
            tms.update_address(awb, line1=line1, city=city, pincode=pincode, landmark=landmark),
            "the address is updated.",
        )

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
                raise _Refused("REFUSED: ask for the house or street and the city.")
            pincode = await given(conversation, pincode)
            async with lock(conversation.awb):
                return await save_address(
                    conversation.awb, line1.strip(), city.strip(), pincode, landmark.strip()
                )
        except _Refused as refusal:
            return str(refusal)
        except TmsError:
            return unsure(conversation.awb, "address")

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
            return unsure(conversation.awb, "address")

    async def switch_to_prepaid(runtime: ToolRuntime) -> str:
        """Move a cash-on-delivery order to online payment and send the customer a payment link.
        Only after they say yes to switching. Asking whether they can pay online is not a yes:
        answer, and ask if you should switch."""
        try:
            conversation = await current(runtime)
        except _Refused as refusal:
            return str(refusal)
        async with lock(conversation.awb):
            return await run(
                tms.switch_to_prepaid(conversation.awb), "a payment link is on its way."
            )

    async def confirm_return(reason: str, runtime: ToolRuntime) -> str:
        """Send the parcel back to the seller. This ends the delivery, so first ask the customer
        whether to return it, and call this only after they say yes in a later message. A
        condition or bargaining ("give a discount and I will take it") is not a refusal."""
        try:
            conversation = await current(runtime)
            said = await conversations.messages(conversation.id)
            # Their first message cannot be both the refusal and the yes to being asked.
            if sum(message.sender == "customer" for message in said) < 2:
                raise _Refused(
                    "REFUSED: not confirmed yet. Ask whether to return the parcel, and call this "
                    "after they say yes."
                )
        except _Refused as refusal:
            return str(refusal)
        async with lock(conversation.awb):
            return await run(
                tms.confirm_rto(conversation.awb, reason), "the parcel will be returned."
            )

    async def stop_messaging(goodbye: str, runtime: ToolRuntime) -> str:
        """The customer asks for no more messages: STOP, or clearly to stop messaging or calling
        them, in any language. An insult, or "leave me alone" said in anger (परेशान मत करो), is
        not that: use hand_to_ops. goodbye is one short line in their language; it is the last
        message they get."""
        try:
            conversation = await current(runtime)
        except _Refused as refusal:
            return str(refusal)
        async with lock(conversation.awb):
            await channel.send(conversation.id, goodbye)
            # Our own list first: it holds even if the TMS cannot be reached.
            await conversations.opt_out(conversation.id)
            await conversations.update(conversation.id, status="closed")
            result = await run(
                tms.opt_out(conversation.awb), "the customer is opted out.", always=True
            )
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
