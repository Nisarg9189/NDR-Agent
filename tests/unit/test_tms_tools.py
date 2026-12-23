from __future__ import annotations

from datetime import UTC, datetime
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
from ndr_agent.tools.tms_tools import NOT_CONFIRMED, NOT_OURS, build_tms_tools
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
        self.tools = build_tms_tools(
            client, self.conversations, StoreChannel(self.conversations), clock=lambda: NOW
        )
        self.id = ""

    async def open(self) -> Rig:
        self.id = (await self.conversations.start(awb=AWB, phone="9000000001")).id
        return self

    async def call(self, name: str, **args: Any) -> str:
        tool = next(t for t in self.tools if t.name == name)
        runtime = SimpleNamespace(config={"configurable": {"thread_id": self.id}})
        return await tool.coroutine(runtime=runtime, **args)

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


async def test_an_address_and_then_a_landmark_are_saved() -> None:
    rig = await Rig().open()
    await rig.call("update_address", line1="Flat 2", city="Pune", pincode="411001")
    assert (await rig.call("add_landmark", landmark="Near the park")).startswith("DONE")
    assert rig.shipment["address"] == {
        "line1": "Flat 2",
        "landmark": "Near the park",
        "city": "Pune",
        "pincode": "411001",
    }


async def test_prepaid_and_return_reach_the_tms() -> None:
    rig = await Rig().open()
    assert (await rig.call("switch_to_prepaid")).startswith("DONE")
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
    call = {"name": "reschedule", "args": {"date_iso": "2026-12-23", "slot": "morning"}, "id": "1"}
    model = Scripted(messages=iter([AIMessage("", tool_calls=[call]), AIMessage("Booked.")]))
    agent = create_deep_agent(model=model, tools=rig.tools)
    result = await agent.ainvoke(
        {"messages": [("user", "kal subah")]}, config={"configurable": {"thread_id": rig.id}}
    )
    (answer,) = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert answer.content.startswith("DONE")
    assert rig.shipment["next_attempt"] == {"date": "2026-12-23", "slot": "morning"}
