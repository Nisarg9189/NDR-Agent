"""Every change to a shipment, for the agent's tools and for the team in the console.

One class for both, so the same checks hold whoever makes the change, and so two of them never
write to one shipment at a time. A result starting with "DONE" means the TMS shows the change.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime, timedelta
from typing import Literal, cast
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ndr_agent.adapters.tms import ShipmentWrite, TmsClient, TmsError
from ndr_agent.later import OPT_OUT, LaterSaves, Plan
from ndr_agent.redact import CITIES, city_at_end

IST = ZoneInfo("Asia/Kolkata")
Slot = Literal["morning", "afternoon", "evening"]
DAYS_AHEAD = 3
#: The hour in India from which a slot can no longer be booked for the same day. The brief gives no
#: hours: these are our assumption. The console has the same ones in `frontend/ops/src/changes.ts`.
LAST_HOUR: dict[Slot, int] = {"morning": 12, "afternoon": 16, "evening": 20}
PINCODE = re.compile(r"[1-9]\d{5}")
#: A pincode, or a mistyped one. House and sector numbers are shorter.
LONG_NUMBER = re.compile(r"\d{5,}")
#: What a customer wrote around a landmark, which masking can leave on the wrong side of it.
_LABEL = r"(?:landmark|लैंडमार्क|லேண்ட்மார்க்)"
LEFT_LABEL = re.compile(
    rf"[\s,]+(?:{_LABEL}|near|ke paas|ke saamne|के पास|के सामने|அருகில்)[\s,.:-]*$", re.IGNORECASE
)
_LANDMARK_INSIDE = re.compile(rf"[\s,]+{_LABEL}[\s:]+([^,]+)$", re.IGNORECASE)
#: "…, near SBI ATM" or "…, SBI ATM ke paas", as the last part of the line.
_NEAR_INSIDE = re.compile(
    r",\s*(?:near\s+([^,]+)|([^,]+?)\s+(?:ke paas|ke saamne|के पास|के सामने|அருகில்))$",
    re.IGNORECASE,
)
_LABEL_FIRST = re.compile(rf"^(?:{_LABEL}|near)[\s:]+", re.IGNORECASE)
#: A mistyped pincode, as the last part of the line.
_PIN_AT_END = re.compile(r",\s*(?:pin\s*(?:code)?\s*)?\d{5,6}$", re.IGNORECASE)


NOT_CONFIRMED = (
    "NOT CONFIRMED: the TMS has not shown this change. Do not tell the customer it is done; say "
    "our team will confirm it."
)
#: Added when it is kept (`later.py`).
STILL_TRYING = (
    " It is tried again on its own for up to a day, and the customer gets a message once it is "
    "saved. Only if they no longer want it, call cancel_unsaved_change."
)
#: Each change's TMS route, which is its name in the timeline.
ROUTE = {
    "reschedule": "reattempt",
    "address": "address",
    "landmark": "address",
    "prepaid": "payment-mode",
    "return": "rto",
    OPT_OUT: "opt-out",
}


#: Shipment statuses after which nothing may be changed. The sandbox never reports DELIVERED; it is
#: what a real TMS is assumed to say.
FINISHED = {
    "DELIVERED": "this parcel is already delivered",
    "RTO_CONFIRMED": "this parcel is already going back to the seller",
}


RETURNED = "the parcel will be returned."
#: How the timeline marks a change a person made.
BY_TEAM = "DONE by our team:"


class Refused(Exception):
    """A check failed; the message is for the model."""


def tidy_address(line1: str, landmark: str) -> tuple[str, str]:
    """The landmark in its own field, without the words around it, and no pincode in the line.

    The LLM sees placeholders, so it cannot always do this itself."""
    line1 = _PIN_AT_END.sub("", line1)
    if inside := _LANDMARK_INSIDE.search(line1) or _NEAR_INSIDE.search(line1):
        line1 = line1[: inside.start()]
        found = next(filter(None, inside.groups()))
        landmark = f"{found} {landmark}" if landmark not in found else found
    return LEFT_LABEL.sub("", line1), _LABEL_FIRST.sub("", landmark)


def said_near(line1: str, landmark: str, said: Iterable[str]) -> tuple[str, str]:
    """Move the line's last part to the landmark if the customer called it one ("SBI ATM ke paas").

    The LLM at times drops their "near" and leaves the place in the line, where nothing tells it
    from a street. A line with only a house and one more part is left alone: that part may be the
    street."""
    rest, _, last = (part.strip() for part in line1.rpartition(","))
    if "," not in rest or landmark.casefold() not in ("", last.casefold()):
        return line1, landmark
    place = r"\s+".join(map(re.escape, last.split()))
    near = re.compile(
        rf"(?:\bnear|\b{_LABEL})[\s:]+(?:the\s+)?{place}(?!\w)"
        rf"|(?<!\w){place}\s+(?:ke? paa?s|ke saa?mne|के पास|के सामने|அருகில்|பக்கத்தில்)",
        re.IGNORECASE,
    )
    return (rest, last) if any(map(near.search, said)) else (line1, landmark)


class TeamChange(BaseModel):
    """What a person fills in on the console."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    action: Literal["reschedule", "address", "landmark", "prepaid", "return"]
    date: str = Field("", max_length=10)
    slot: Slot = "morning"
    line1: str = Field("", max_length=200)
    landmark: str = Field("", max_length=100)
    city: str = Field("", max_length=60)
    pincode: str = Field("", max_length=10)

    @model_validator(mode="after")
    def _complete(self) -> TeamChange:
        needed = {
            "reschedule": (self.date,),
            "address": (self.line1, self.city, self.pincode),
            "landmark": (self.landmark,),
        }
        if not all(needed.get(self.action, ())):
            raise ValueError("something is missing")
        return self


def open_slots(now: datetime) -> dict[date, list[Slot]]:
    """The days that can be booked, with their slots. The TMS takes up to `DAYS_AHEAD` days, where a
    Sunday counts but cannot be booked. It also takes a slot that is over today; we do not."""
    now = now.astimezone(IST)
    days = [now.date() + timedelta(days=ahead) for ahead in range(DAYS_AHEAD + 1)]
    left = [slot for slot, hour in LAST_HOUR.items() if now.hour < hour]
    slots = {day: left if day == days[0] else list(LAST_HOUR) for day in days}
    return {day: open_ for day, open_ in slots.items() if open_ and day.weekday() != 6}


class ShipmentChanges:
    def __init__(
        self,
        tms: TmsClient,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        note: Callable[[str, str, str], None] = lambda _awb, _action, _detail: None,
    ) -> None:
        self._tms = tms
        self._clock = clock
        self._note = note
        self._locks: dict[str, asyncio.Lock] = {}
        #: Keeps what the TMS could not save. Without it, only the team is told.
        self.later: LaterSaves | None = None

    def lock(self, awb: str) -> asyncio.Lock:
        """Hold it for a change: the model may call two tools at once."""
        return self._locks.setdefault(awb, asyncio.Lock())

    def today(self) -> date:
        return self._clock().astimezone(IST).date()

    def day(self, date_iso: str, slot: Slot) -> date:
        """The day, if we can deliver on it in that slot."""
        try:
            day = date.fromisoformat(date_iso)
        except ValueError:
            raise Refused("REFUSED: write the date as YYYY-MM-DD.") from None
        bookable = open_slots(self._clock())
        if day not in bookable:
            raise Refused(
                f"REFUSED: offer a day from {min(bookable)} to {max(bookable)}, not a Sunday."
            )
        if slot not in bookable[day]:
            left = " or ".join(bookable[day])
            raise Refused(f"REFUSED: the {slot} is over today. Offer today {left}, or a later day.")
        return day

    async def serviceable(self, pincode: str) -> None:
        if not PINCODE.fullmatch(pincode):
            raise Refused("REFUSED: a pincode is six digits. Ask the customer for it again.")
        answer = await self._tms.pincode(pincode)
        if not (answer.get("valid") and answer.get("serviceable")):
            raise Refused(f"REFUSED: we do not deliver to pincode {pincode}. Ask for another.")

    async def reschedule(self, awb: str, day: date, slot: Slot, *, team: bool = False) -> str:
        return await self._save(
            awb, Plan("reschedule", {"date": day.isoformat(), "slot": slot}, team)
        )

    async def address(
        self, awb: str, line1: str, city: str, pincode: str, landmark: str, *, team: bool = False
    ) -> str:
        return await self._save(
            awb, Plan("address", _checked(line1, city, pincode, landmark), team)
        )

    async def landmark(self, awb: str, landmark: str, *, team: bool = False) -> str:
        """Added to the address already on the order."""
        return await self._save(awb, Plan("landmark", {"landmark": landmark}, team))

    async def prepaid(self, awb: str, *, team: bool = False) -> str:
        return await self._save(awb, Plan("prepaid", team=team))

    async def give_back(self, awb: str, reason: str, *, team: bool = False) -> str:
        return await self._save(awb, Plan("return", {"reason": reason}, team))

    async def opt_out(self, awb: str) -> str:
        """Sent whatever the shipment's status: an opt-out must not wait."""
        return await self._save(awb, Plan(OPT_OUT))

    async def by_team(self, awb: str, change: TeamChange) -> str:
        """A person's change. No yes is looked for in the chat: they spoke to the customer."""
        async with self.lock(awb):
            try:
                if change.action == "reschedule":
                    day = self.day(change.date, change.slot)
                    return await self.reschedule(awb, day, change.slot, team=True)
                if change.action == "address":
                    return await self.address(
                        awb, change.line1, change.city, change.pincode, change.landmark, team=True
                    )
                if change.action == "landmark":
                    return await self.landmark(awb, change.landmark, team=True)
                if change.action == "prepaid":
                    return await self.prepaid(awb, team=True)
                return await self.give_back(awb, "Confirmed by our team", team=True)
            except Refused as refusal:
                return str(refusal)

    async def again(self, awb: str, plan: Plan) -> str:
        """One more try at a change that could not be saved. Hold the lock."""
        try:
            return await self._save(awb, plan, again=True)
        except Refused as refusal:
            return str(refusal)

    def unsure(self, awb: str, action: str) -> str:
        """The TMS failed before we knew what to write. Noted, so the team is told."""
        self._note(awb, f"tms.{action}", NOT_CONFIRMED)
        return NOT_CONFIRMED

    async def _save(self, awb: str, plan: Plan, *, again: bool = False) -> str:
        try:
            write, done = await self._write(awb, plan)
            if again:
                write.max_attempts = 1  # the next try is minutes away, and customers are waiting
            blocked = "" if plan.action == OPT_OUT else await self._blocked(awb, write)
            result = blocked or await _attempt(write, done)
        except TmsError:
            result = NOT_CONFIRMED
        saved = result.startswith("DONE")
        if again and not saved:
            return result  # the timeline has it already
        noted = result.replace("DONE:", BY_TEAM, 1) if plan.team else result
        self._note(awb, f"tms.{ROUTE[plan.action]}", noted)
        if self.later and not again:
            if saved:
                await self.later.replaced(awb, plan)
            elif result == NOT_CONFIRMED and await self.later.keep(awb, plan):
                result += STILL_TRYING
        return result

    async def _write(self, awb: str, plan: Plan) -> tuple[ShipmentWrite, str]:
        """The write and what is true once it is done."""
        args = plan.args
        if plan.action == "reschedule":
            slot = cast(Slot, args["slot"])
            day = self.day(args["date"], slot)  # by a later try, the slot may be over
            write = self._tms.reschedule(awb, day.isoformat(), slot)
            return write, f"delivery booked for {day} in the {slot}."
        if plan.action == "prepaid":
            return self._tms.switch_to_prepaid(awb), "a payment link is on its way."
        if plan.action == "return":
            return self._tms.confirm_rto(awb, args["reason"]), RETURNED
        if plan.action == OPT_OUT:
            return self._tms.opt_out(awb), "the customer is opted out."
        if plan.action == "landmark":
            now = (await self._tms.shipment(awb))["address"]
            args = _checked(now["line1"], now["city"], now["pincode"], args["landmark"])
        await self.serviceable(args["pincode"])
        return self._tms.update_address(awb, **args), "the address is updated."

    async def _blocked(self, awb: str, write: ShipmentWrite) -> str:
        """Why the shipment can no longer be changed; empty if it can."""
        shipment = await self._tms.shipment(awb)
        if why := FINISHED.get(str(shipment.get("status"))):
            return f"REFUSED: {why}. Tell the customer, and hand over if they disagree."
        write.start_from(shipment)
        return ""


def _checked(line1: str, city: str, pincode: str, landmark: str) -> dict[str, str]:
    """An address as the TMS should have it, or `Refused`."""
    line1, landmark = tidy_address(line1, landmark)
    line1, named = city_at_end(line1)
    city = CITIES.get(city.lower(), city)
    if named and named != city:
        raise Refused(
            f"REFUSED: line1 ends with the city {named}, but city is {city}. Send {named} as "
            "the city if that is where the customer wants it, or ask them."
        )
    # A mistyped pincode has been filed in both of these before.
    if LONG_NUMBER.search(line1):
        raise Refused(
            "REFUSED: line1 holds a long number, which looks like a pincode. Send line1 "
            "again without it."
        )
    if landmark and not any(character.isalpha() for character in landmark):
        raise Refused(
            "REFUSED: a landmark is a place, not a number. Send the place the customer named, "
            "and keep it out of line1; leave landmark empty if they named none."
        )
    return {"line1": line1, "city": city, "pincode": pincode, "landmark": landmark}


async def _attempt(write: ShipmentWrite, done: str) -> str:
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
