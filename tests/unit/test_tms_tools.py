from __future__ import annotations

from datetime import UTC, date, datetime, time
from types import SimpleNamespace
from typing import Any

import pytest
from deepagents import create_deep_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.store.memory import InMemoryStore

from ndr_agent.adapters.channel import StoreChannel
from ndr_agent.adapters.conversations import ConversationStore
from ndr_agent.adapters.tms import RateLimiter, TmsClient
from ndr_agent.changes import IST, NOT_CONFIRMED, open_slots, said_near, tidy_address
from ndr_agent.tools.tms_tools import NOT_OURS, build_tms_tools
from tests.fake_tms import FakeTms

AWB = "DLV0001"
#: Tuesday 22 December 2026, 10:00 UTC.
NOW = datetime(2026, 12, 22, 10, 0, tzinfo=UTC)


async def _no_wait(_seconds: float) -> None:
    return None


class Rig:
    def __init__(self) -> None:
        self.tms = FakeTms()
        self.conversations = ConversationStore(InMemoryStore(), secret=b"test")
        client = TmsClient(
            "key", transport=self.tms.transport(), limiter=RateLimiter(1000), sleep=_no_wait
        )
        self.noted: list[str] = []
        self.tools = build_tms_tools(
            client,
            self.conversations,
            StoreChannel(self.conversations),
            clock=lambda: NOW,
            note=lambda _awb, action, _detail: self.noted.append(action),
        )
        self.id = ""

    async def open(self) -> Rig:
        self.id = (await self.conversations.start(awb=AWB, phone="9000000001")).id
        return self

    async def call(self, name: str, *, said: bool = True, **args: Any) -> str:
        """`said`: the customer has written the pincode, or said yes to the day and slot."""
        if said and name == "reschedule":
            await self.asks(f"{args['date_iso']} in the {args['slot']}?")
        if said and "pincode" in args:
            await self.conversations.add(self.id, "customer", args["pincode"])
        tool = next(t for t in self.tools if t.name == name)
        runtime = SimpleNamespace(config={"configurable": {"thread_id": self.id}})
        return await tool.coroutine(runtime=runtime, **args)

    async def asks(self, question: str, answer: str = "yes") -> None:
        await self.conversations.add(self.id, "agent", question)
        await self.conversations.add(self.id, "customer", answer)

    @property
    def shipment(self) -> dict[str, Any]:
        return self.tms.shipments[AWB]


def test_the_model_is_never_asked_for_a_shipment() -> None:
    for tool in Rig().tools:
        assert tool.description
        assert not {"awb", "runtime"} & set(tool.tool_call_schema.model_json_schema()["properties"])


async def test_a_reschedule_is_booked_once() -> None:
    rig = await Rig().open()
    for _ in range(2):
        assert (await rig.call("reschedule", date_iso="2026-12-23", slot="evening")).startswith(
            "DONE"
        )
    assert rig.shipment["next_attempt"] == {"date": "2026-12-23", "slot": "evening"}
    assert len(rig.tms.writes()) == 1


@pytest.mark.parametrize("day", ["2026-12-21", "2026-12-26", "2026-12-27", "tomorrow"])
async def test_a_day_outside_the_rules_is_not_booked(day: str) -> None:
    rig = await Rig().open()
    assert (await rig.call("reschedule", date_iso=day, slot="morning")).startswith("REFUSED")
    assert rig.tms.writes() == []


@pytest.mark.parametrize("pincode", ["999999", "1234", "abcdef"])
async def test_an_address_we_cannot_deliver_to_is_not_saved(pincode: str) -> None:
    rig = await Rig().open()
    answer = await rig.call("update_address", line1="Flat 2", city="Pune", pincode=pincode)
    assert answer.startswith("REFUSED") and rig.tms.writes() == []


async def test_a_number_is_not_a_landmark() -> None:
    rig = await Rig().open()
    answer = await rig.call(
        "update_address", line1="Flat 2", city="Pune", pincode="411001", landmark="40002"
    )
    assert answer.startswith("REFUSED") and rig.tms.writes() == []


async def test_a_mistyped_pincode_is_not_saved_in_the_street_line() -> None:
    rig = await Rig().open()
    address = {"city": "Pune", "pincode": "411001"}
    answer = await rig.call("update_address", line1="Flat 2 40002 Road", **address)
    assert answer.startswith("REFUSED") and rig.tms.writes() == []
    await rig.call("update_address", line1="Flat 2, 40002", **address)
    assert rig.shipment["address"]["line1"] == "Flat 2"


@pytest.mark.parametrize(
    ("line1", "landmark", "tidy"),
    [
        ("Plot 9, Lane 4", "landmark SBI ATM", ("Plot 9, Lane 4", "SBI ATM")),
        ("Plot 9, landmark Reliance Fresh", "", ("Plot 9", "Reliance Fresh")),
        ("Plot 9, landmark Reliance", "Fresh", ("Plot 9", "Reliance Fresh")),
        ("Plot 9, landmark SBI ATM", "SBI ATM", ("Plot 9", "SBI ATM")),
        ("Plot 9, landmark SBI ATM, 40002", "", ("Plot 9", "SBI ATM")),
        ("Plot 9, near", "SBI ATM", ("Plot 9", "SBI ATM")),
        ("Plot 9, Lane 4, near SBI ATM", "", ("Plot 9, Lane 4", "SBI ATM")),
        ("Plot 9, near SBI ATM", "SBI ATM", ("Plot 9", "SBI ATM")),
        ("Plot 9, SBI ATM ke paas", "", ("Plot 9", "SBI ATM")),
        ("Plot 9, एसबीआई एटीएम के पास", "", ("Plot 9", "एसबीआई एटीएम")),
        ("near SBI ATM", "", ("near SBI ATM", "")),
        ("Plot 9, ke paas", "SBI ATM", ("Plot 9", "SBI ATM")),
        ("Flat 2, Landmark Towers, MG Road", "", ("Flat 2, Landmark Towers, MG Road", "")),
        ("Flat 2, Nearby Colony", "Nearline Mall", ("Flat 2, Nearby Colony", "Nearline Mall")),
    ],
)
def test_the_landmark_ends_up_in_its_own_field(
    line1: str, landmark: str, tidy: tuple[str, str]
) -> None:
    assert tidy_address(line1, landmark) == tidy


@pytest.mark.parametrize(
    ("line1", "landmark", "said", "moved"),
    [
        ("B-17, Green Park, SBI ATM", "", "B-17, Green Park, SBI ATM के पास", True),
        ("B-17, Green Park, SBI ATM", "", "B-17, Green Park, sbi  atm ke pas, 411001", True),
        ("B-17, Green Park, SBI ATM", "", "it is near the SBI ATM", True),
        ("B-17, Green Park, SBI ATM", "", "B-17, Green Park, SBI ATM அருகில்", True),
        ("B-17, Green Park, SBI ATM", "", "B-17, Green Park, landmark SBI ATM", True),
        ("B-17, Green Park, SBI ATM", "SBI ATM", "SBI ATM ke paas", True),
        ("B-17, Green Park, SBI ATM", "", "B-17, Green Park, SBI ATM", False),
        ("B-17, Green Park, SBI ATM", "City Mall", "near SBI ATM and City Mall", False),
        ("B-17, Lane 4, MG Road", "", "B-17, Lane 4, MG Road, near SBI ATM", False),
        ("B-17, MG Road", "", "B-17, near MG Road", False),  # it may be the only street
        ("SBI ATM", "", "near SBI ATM", False),
    ],
)
def test_a_place_the_customer_called_near_is_the_landmark(
    line1: str, landmark: str, said: str, moved: bool
) -> None:
    expected = ("B-17, Green Park", "SBI ATM") if moved else (line1, landmark)
    assert said_near(line1, landmark, ["hello", said]) == expected


async def test_a_landmark_left_in_the_line_is_saved_as_the_landmark() -> None:
    rig = await Rig().open()
    await rig.conversations.add(rig.id, "customer", "Flat 2, Sector 21, Reliance Fresh ke paas")
    await rig.call(
        "update_address", line1="Flat 2, Sector 21, Reliance Fresh", city="Pune", pincode="411001"
    )
    saved = rig.shipment["address"]
    assert (saved["line1"], saved["landmark"]) == ("Flat 2, Sector 21", "Reliance Fresh")


async def test_a_city_is_saved_by_the_name_the_tms_uses() -> None:
    rig = await Rig().open()
    await rig.call("update_address", line1="Flat 2", city="Bangalore", pincode="560001")
    assert rig.shipment["address"]["city"] == "Bengaluru"


async def test_the_word_landmark_is_not_left_in_the_street_line() -> None:
    rig = await Rig().open()
    await rig.call(
        "update_address", line1="B-17, Green Park, landmark", city="Pune", pincode="411001"
    )
    assert rig.shipment["address"]["line1"] == "B-17, Green Park"


@pytest.mark.parametrize("status", ["DELIVERED", "RTO_CONFIRMED"])
async def test_a_finished_shipment_is_not_changed(status: str) -> None:
    rig = await Rig().open()
    rig.shipment["status"] = status
    for name, args in (
        ("reschedule", {"date_iso": "2026-12-23", "slot": "evening"}),
        ("update_address", {"line1": "Flat 2", "city": "Pune", "pincode": "411001"}),
        ("switch_to_prepaid", {}),
    ):
        assert (await rig.call(name, **args)).startswith("REFUSED")
    assert rig.tms.writes() == []
    assert (await rig.call("stop_messaging", goodbye="Bye.")).startswith("DONE")
    assert rig.shipment["opted_out"]


async def test_a_city_in_the_street_line_has_to_match() -> None:
    rig = await Rig().open()
    address = {"line1": "Flat 12, Baner Road, Pune", "pincode": "411045"}
    answer = await rig.call("update_address", city="Mumbai", **address)
    assert answer.startswith("REFUSED") and "Pune" in answer and rig.tms.writes() == []
    assert (await rig.call("update_address", city="Pune", **address)).startswith("DONE")
    assert rig.shipment["address"]["line1"] == "Flat 12, Baner Road"


async def test_an_address_without_a_landmark_is_confirmed_once() -> None:
    rig = await Rig().open()
    for _ in range(2):
        answer = await rig.call("update_address", line1="Flat 2", city="Pune", pincode="411001")
        assert answer.startswith("DONE")
    assert rig.shipment["address"]["landmark"] is None and len(rig.tms.writes()) == 1


async def test_an_address_and_then_a_landmark_are_saved() -> None:
    rig = await Rig().open()
    await rig.call("update_address", line1="Flat 2", city="Pune", pincode="411001")
    assert (await rig.call("add_landmark", landmark="Near the park")).startswith("DONE")
    assert rig.shipment["address"] == {
        "line1": "Flat 2",
        "landmark": "the park",
        "city": "Pune",
        "pincode": "411001",
    }


async def test_a_first_message_cannot_return_the_parcel() -> None:
    rig = await Rig().open()
    await rig.conversations.add(rig.id, "customer", "Discount do toh le lunga")
    assert (await rig.call("confirm_return", reason="discount")).startswith("REFUSED")
    assert rig.tms.writes() == []


async def test_prepaid_and_return_reach_the_tms() -> None:
    rig = await Rig().open()
    assert (await rig.call("switch_to_prepaid")).startswith("DONE")
    for text in ("I do not want it", "Yes"):
        await rig.conversations.add(rig.id, "customer", text)
    assert (await rig.call("confirm_return", reason="refused")).startswith("DONE")
    assert [e["event"] for e in rig.shipment["timeline"]][1:] == [
        "PAYMENT_LINK_SENT",
        "RTO_CONFIRMED",
    ]


async def test_an_unconfirmed_write_is_never_reported_as_done() -> None:
    rig = await Rig().open()
    for _ in range(5):
        rig.tms.fail_next("POST", "500")
    assert await rig.call("switch_to_prepaid") == NOT_CONFIRMED


async def test_stop_says_goodbye_once_and_then_nothing_acts() -> None:
    rig = await Rig().open()
    assert (await rig.call("stop_messaging", goodbye="Okay, no more messages.")).startswith("DONE")
    assert rig.shipment["opted_out"]
    assert [m.text for m in await rig.conversations.messages(rig.id)] == ["Okay, no more messages."]
    assert rig.noted == ["opted_out", "tms.opt-out"]
    assert await rig.call("switch_to_prepaid") == NOT_OURS


async def test_nothing_is_written_after_ops_takes_over() -> None:
    rig = await Rig().open()
    await rig.conversations.update(rig.id, status="human")
    assert await rig.call("reschedule", date_iso="2026-12-23", slot="morning") == NOT_OURS
    assert rig.tms.calls == []


class Scripted(GenericFakeChatModel):
    def bind_tools(self, tools: Any, **kwargs: Any) -> Scripted:
        return self


async def test_a_deep_agent_calls_a_tool_for_its_own_conversation() -> None:
    rig = await Rig().open()
    await rig.asks("Kal subah?", "haan")
    call = {"name": "reschedule", "args": {"date_iso": "2026-12-23", "slot": "morning"}, "id": "1"}
    model = Scripted(messages=iter([AIMessage("", tool_calls=[call]), AIMessage("Booked.")]))
    agent = create_deep_agent(model=model, tools=rig.tools)
    result = await agent.ainvoke(
        {"messages": [("user", "haan")]}, config={"configurable": {"thread_id": rig.id}}
    )
    (answer,) = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert answer.content.startswith("DONE")
    assert rig.shipment["next_attempt"] == {"date": "2026-12-23", "slot": "morning"}


NEW = {"line1": "Flat 2, Baner Road", "city": "Pune"}


async def test_a_pincode_the_customer_never_gave_is_neither_checked_nor_saved() -> None:
    rig = await Rig().open()
    await rig.conversations.add(rig.id, "customer", "Flat 2, Baner Road, 98411001")
    await rig.conversations.add(rig.id, "agent", "Is it 411001?")
    for answer in (
        await rig.call("check_pincode", said=False, pincode="411001"),
        await rig.call("update_address", said=False, pincode="411001", **NEW),
    ):
        assert answer.startswith("REFUSED: the customer has not given this pincode")
    assert rig.tms.writes() == []


@pytest.mark.parametrize("wrote", ["pin 411 001", "४११००१", "Pune-411001.", "4-1-1-0-0-1"])
async def test_a_pincode_counts_however_the_customer_wrote_it(wrote: str) -> None:
    rig = await Rig().open()
    await rig.conversations.add(rig.id, "customer", wrote)
    answer = await rig.call("update_address", said=False, pincode="411001", **NEW)
    assert answer.startswith("DONE")


async def test_the_same_pincode_is_read_from_the_order() -> None:
    rig = await Rig().open()
    address = {"line1": "Flat 2, Hill Road", "city": "Mumbai", "pincode": "same"}
    assert (await rig.call("update_address", said=False, **address)).startswith("DONE")
    assert rig.shipment["address"]["pincode"] == "400013"


async def test_a_day_and_slot_are_not_booked_before_they_are_read_back() -> None:
    rig = await Rig().open()
    book = {"date_iso": "2026-12-23", "slot": "evening", "said": False}
    await rig.conversations.add(rig.id, "customer", "tomorrow evening")
    assert (await rig.call("reschedule", **book)).startswith("REFUSED: not confirmed")
    await rig.asks("Morning, afternoon or evening?", "tomorrow evening")
    assert (await rig.call("reschedule", **book)).startswith("REFUSED: not confirmed")
    await rig.asks("Tomorrow evening, is that right?", "no, the day after")
    other = book | {"date_iso": "2026-12-24"}
    assert (await rig.call("reschedule", **other)).startswith("REFUSED: not confirmed")
    assert rig.tms.writes() == []
    await rig.asks("Thursday evening, is that right?")
    assert (await rig.call("reschedule", **other)).startswith("DONE")


async def test_an_upset_customer_is_offered_a_person_before_being_handed_over() -> None:
    rig = await Rig().open()
    handed = {"message": "A team member will help.", "why": "upset"}
    assert "customer_upset first" in await rig.call("hand_to_ops", **handed)
    assert (await rig.call("customer_upset")).startswith("DONE")
    assert (await rig.conversations.get(rig.id)).status == "open"
    assert "hand_to_ops now" in await rig.call("customer_upset")
    assert (await rig.call("hand_to_ops", **handed)).startswith("DONE")
    assert (await rig.conversations.get(rig.id)).status == "human"
    assert rig.noted == ["customer_upset", "handed_to_ops"]


async def test_someone_who_asks_for_a_person_gets_one_at_once() -> None:
    rig = await Rig().open()
    done = await rig.call("hand_to_ops", message="A team member will help.", why="asked")
    assert done.startswith("DONE")


@pytest.mark.parametrize(
    ("today", "days"),
    [
        (date(2026, 12, 22), [22, 23, 24, 25]),
        (date(2026, 12, 24), [24, 25, 26]),  # Sunday is the third day; Monday is the fourth
        (date(2026, 12, 27), [28, 29, 30]),
    ],
)
def test_a_sunday_uses_up_one_of_the_days_ahead(today: date, days: list[int]) -> None:
    morning = datetime.combine(today, time(9), IST)
    assert [day.day for day in open_slots(morning)] == days


@pytest.mark.parametrize(
    ("at", "left"),
    [
        (time(11, 59), ["morning", "afternoon", "evening"]),
        (time(12), ["afternoon", "evening"]),
        (time(16), ["evening"]),
        (time(19, 59), ["evening"]),
        (time(20), None),  # today is gone
    ],
)
def test_a_slot_that_is_over_today_is_not_open(at: time, left: list[str] | None) -> None:
    today = date(2026, 12, 22)
    slots = open_slots(datetime.combine(today, at, IST).astimezone(UTC))
    assert slots.get(today) == left
    assert slots[date(2026, 12, 23)] == ["morning", "afternoon", "evening"]


async def test_a_slot_that_is_over_is_refused_even_after_a_yes() -> None:
    rig = await Rig().open()  # it is 15:30 in India
    answer = await rig.call("reschedule", date_iso="2026-12-22", slot="morning")
    assert answer == (
        "REFUSED: the morning is over today. Offer today afternoon or evening, or a later day."
    )
    assert rig.tms.writes() == []
    assert (await rig.call("reschedule", date_iso="2026-12-22", slot="evening")).startswith("DONE")
