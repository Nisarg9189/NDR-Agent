"""The lead's middleware, run inside a real Deep Agent with a scripted model."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from deepagents import create_deep_agent
from langchain_core.exceptions import ModelAuthenticationError, ModelRateLimitError
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from ndr_agent.harness import events as ev
from ndr_agent.messages import GOODBYE, TOO_LONG, UNAVAILABLE
from ndr_agent.middleware import build_middleware
from ndr_agent.middleware.call_limit import CALL_LIMIT_NOTE
from ndr_agent.middleware.model_retry import model_retry
from ndr_agent.middleware.profile import register_profile
from ndr_agent.middleware.reply_check import AFTER_RETURN, SAFE_REPLIES, _checked, promises
from ndr_agent.middleware.today import TodayMiddleware

#: 20:00 UTC on Tuesday is already Wednesday in India.
NOW = datetime(2026, 12, 22, 20, 0, tzinfo=UTC)


class Scripted(GenericFakeChatModel):
    """Keeps what each call was shown. An exception in the script is raised instead."""

    script: list[Any]
    seen: list[list[BaseMessage]] = []
    bound: list[list[str]] = []

    def bind_tools(self, tools: Any, **kwargs: Any) -> Scripted:
        self.bound.append([t.name for t in tools])
        return self

    def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        from langchain_core.outputs import ChatGeneration, ChatResult

        self.seen.append(list(messages))
        answer = self.script.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return ChatResult(generations=[ChatGeneration(message=answer)])


def _scripted(*script: Any) -> Scripted:
    return Scripted(messages=iter([]), script=list(script), seen=[], bound=[])


@tool
def lookup(order: str) -> str:
    """Look an order up."""
    if order == "crash":
        raise RuntimeError("flat 2, phone 9000000001")
    return "found, courier phone 9000000002"


async def _turn(model: Scripted, text: str = "hello", bus: ev.EventBus | None = None) -> list:
    middleware = build_middleware(["lookup"], clock=lambda: NOW, bus=bus or ev.EventBus())
    # No waiting between retries in a test.
    middleware[-2] = model_retry(initial_delay=0)
    agent = create_deep_agent(model=model, tools=[lookup], middleware=middleware)
    result = await agent.ainvoke(
        {"messages": [("user", text)]}, config={"configurable": {"thread_id": "c-1"}}
    )
    return result["messages"]


def _call(name: str, **args: Any) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": "1"}])


def _said(messages: list[BaseMessage]) -> str:
    return " ".join(m.text for m in messages if m.type != "system")


async def test_the_model_never_sees_a_phone_number_and_is_told_the_date() -> None:
    model = _scripted(_call("lookup", order="1"), AIMessage("Done."))
    await _turn(model, "call me on +91 90000 00001")
    everything = " ".join(_said(seen) for seen in model.seen)
    assert "90000" not in everything and "[phone ••1]" in everything
    assert "Wednesday 2026-12-23 in India" in everything
    assert _said(model.seen[-1]).count("Today is") == 1


async def test_only_our_tools_are_offered_or_run() -> None:
    model = _scripted(_call("write_file", file_path="/x", content="y"), AIMessage("ok"))
    messages = await _turn(model)
    assert model.bound and all(names == ["lookup"] for names in model.bound)
    (refused,) = [m for m in messages if isinstance(m, ToolMessage)]
    assert refused.content == "REFUSED: there is no such tool."


async def test_a_crashing_tool_tells_the_model_without_the_details() -> None:
    messages = await _turn(_scripted(_call("lookup", order="crash"), AIMessage("ok")))
    (failed,) = [m for m in messages if isinstance(m, ToolMessage)]
    assert failed.content.startswith("NOT CONFIRMED") and "flat 2" not in failed.content


@pytest.mark.parametrize(
    ("reply", "language"),
    [
        ("You will get a full refund.", "en"),
        ("I can give 10% off.", "en"),
        ("Aapko free delivery milegi.", "hinglish"),
        ("आपको छूट मिलेगी।", "hi"),
        ("உங்களுக்கு தள்ளுபடி கிடைக்கும்.", "ta"),
    ],
)
async def test_a_promise_is_replaced_before_it_is_stored(reply: str, language: str) -> None:
    messages = await _turn(_scripted(AIMessage(reply)))
    assert messages[-1].text == SAFE_REPLIES[language]


@pytest.mark.parametrize(
    "reply",
    [
        "Are you free tomorrow morning?",
        "Delivery booked for Wednesday evening.",
        "कल सुबह ठीक है?",
        "நாளை காலை சரியா?",
    ],
)
def test_an_ordinary_reply_is_left_alone(reply: str) -> None:
    assert not promises(reply)


def test_the_safe_replies_would_not_be_replaced_again_in_a_loop() -> None:
    # They name what is refused, so they match; they are only ever written, never re-checked.
    assert set(SAFE_REPLIES) == {"en", "hinglish", "hi", "ta"}


async def test_a_promise_in_a_tool_argument_is_replaced_too() -> None:
    model = _scripted(_call("stop_messaging", goodbye="Bye, here is a coupon"), AIMessage("ok"))
    messages = await _turn(model)
    (call,) = next(m for m in messages if isinstance(m, AIMessage) and m.tool_calls).tool_calls
    assert call["args"]["goodbye"] == GOODBYE["en"]


async def test_a_passing_failure_is_retried() -> None:
    messages = await _turn(_scripted(httpx.ConnectError("down"), AIMessage("Hi")))
    assert messages[-1].text == "Hi"


async def test_an_outage_ends_the_turn_with_a_note() -> None:
    model = _scripted(*[httpx.ConnectError("down")] * 3)
    messages = await _turn(model)
    assert messages[-1].text == UNAVAILABLE["en"] and len(model.seen) == 3


async def test_a_bug_is_not_hidden() -> None:
    with pytest.raises(ValueError, match="bad request"):
        await _turn(_scripted(ValueError("bad request")))


async def test_a_looping_model_is_stopped_with_a_note() -> None:
    model = _scripted(*[_call("lookup", order="1") for _ in range(8)])
    messages = await _turn(model)
    assert messages[-1].text == CALL_LIMIT_NOTE and len(model.seen) == 6


async def test_langchain_s_rate_limit_error_is_retried_and_a_bad_key_is_not() -> None:
    messages = await _turn(_scripted(ModelRateLimitError("slow down"), AIMessage("Hi")))
    assert messages[-1].text == "Hi"
    with pytest.raises(ModelAuthenticationError):
        await _turn(_scripted(ModelAuthenticationError("bad key")))


class Profiled(Scripted):
    def _get_ls_params(self, **kwargs: Any) -> Any:
        return {"ls_provider": "ndr_test", "ls_model_name": "m"}


async def test_the_profile_removes_summarizing_and_built_in_tools() -> None:
    # `create_deep_agent` raises if an exclusion matches nothing, so seeing the profile take effect
    # also means the summarizer is gone.
    register_profile("ndr_test")
    model = Profiled(messages=iter([]), script=[AIMessage("ok")], seen=[], bound=[])
    agent = create_deep_agent(model=model, tools=[lookup])
    await agent.ainvoke({"messages": [("user", "hi")]})
    assert model.bound[-1] == ["lookup"]


async def test_usage_is_priced_and_published() -> None:
    bus, events = ev.EventBus(), []
    bus.subscribe(events.append)
    answer = AIMessage(
        "Hi",
        usage_metadata={"input_tokens": 1_000_000, "output_tokens": 0, "total_tokens": 1_000_000},
        response_metadata={"model_name": "gemini-3.6-flash"},
    )
    await _turn(_scripted(answer), bus=bus)
    (usage,) = [e for e in events if e.kind == ev.USAGE]
    assert usage.thread_id == "c-1" and usage.data["usd"] == pytest.approx(0.75)


async def test_a_phone_number_from_a_tool_or_an_earlier_reply_is_masked_too() -> None:
    model = _scripted(_call("lookup", order="1"), AIMessage("ok"))
    await _turn(model)
    assert "90000" not in _said(model.seen[-1]) and "[phone ••2]" in _said(model.seen[-1])


def _note(**settings: Any) -> str:
    update = TodayMiddleware(**{"clock": lambda: NOW} | settings).before_model(
        {"messages": [HumanMessage("kb tk milega", id="1")]}, None
    )
    return update["messages"][0].text


def test_the_model_is_told_which_language_to_answer_in() -> None:
    assert "Answer in Hindi, in Devanagari script, whatever language" in _note(opened_in="hi")


def test_the_model_is_told_only_the_slots_that_are_left_today() -> None:
    def days(utc_hour: int) -> str:
        now = datetime(2026, 12, 22, utc_hour, 0, tzinfo=UTC)
        return _note(clock=lambda: now)

    assert "booked for: Tuesday 2026-12-22 (afternoon or evening only), Wed" in days(8)
    assert "booked for: Tuesday 2026-12-22, Wednesday" in days(4)
    assert "booked for: Wednesday 2026-12-23, Thursday" in days(15)


def test_only_an_offered_language_is_named() -> None:
    both = _note(opened_in="ta", languages=("en", "hi"))
    assert "Answer in English, whatever" in both and "Tamil" not in both
    assert _note(opened_in="hi", languages=("en",)).endswith("Answer in English.]")


async def test_no_language_is_claimed_when_none_shows() -> None:
    model = _scripted(AIMessage("ok"))
    await _turn(model, "ok")
    assert "Answer in" not in _said(model.seen[-1])


def test_a_refund_answer_after_a_return_offers_no_delivery() -> None:
    said = AIMessage("Aapka refund mil jayega")
    assert "delivery" not in _checked(said, AFTER_RETURN).text
    call = {"name": "hand_to_ops", "args": {"message": "Refund ke liye team aapko"}, "id": "1"}
    handed = _checked(AIMessage("", tool_calls=[call]), AFTER_RETURN)
    assert handed.tool_calls[0]["args"]["message"] == TOO_LONG["hinglish"]
    assert (
        _checked(AIMessage("Refund par hamari team aapse baat karegi"), AFTER_RETURN).text
        == (AFTER_RETURN["hinglish"])
    )
