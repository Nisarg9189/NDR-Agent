"""The learning loop: notes saved by a helper after one conversation and read in the next."""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.store.memory import InMemoryStore

from ndr_agent.harness.learning import ObservationStore
from ndr_agent.harness.meter import cost_of
from ndr_agent.lead import LEARNING_MODEL
from ndr_agent.runtime import open_runtime
from tests.fake_tms import FakeTms
from tests.unit.test_api import Scripted, _call, _tomorrow

SKILL = "customer_not_reachable"
NOTE = "A morning slot was offered first and accepted"
EVIDENCE = "phone 9812345678, pincode 560038"


class WithHelper(Scripted):
    """Answers the helper's review on its own, so the lead's script stays in order."""

    reviews: list[str] = []

    def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> ChatResult:
        if "You review one finished" in messages[-1].text:
            self.reviews.append(messages[-1].text)
            report = json.dumps({"observations": [{"text": NOTE, "evidence": [EVIDENCE]}]})
            return ChatResult(generations=[ChatGeneration(message=AIMessage(report))])
        return super()._generate(messages, *args, **kwargs)


def _model(*script: Any) -> WithHelper:
    return WithHelper(messages=iter([]), script=list(script), seen=[], reviews=[])


async def test_one_conversation_s_notes_reach_the_next_prompt() -> None:
    tms, store = FakeTms(), InMemoryStore()
    env = {"NDR_PHONE_SECRET": "s", "NDR_LEARNING": "1"}
    model = _model(
        AIMessage("Tomorrow morning?"),
        _call("reschedule", date_iso=_tomorrow(), slot="morning"),
        AIMessage("Booked."),
        AIMessage("Which day?"),
    )
    async with open_runtime(model=model, store=store, transport=tms.transport(), env=env) as rt:
        ndr = await rt.rescue_for("learn")[1].ndr("DLV0001")
        first, _ = await rt.start("learn", ndr)
        await rt.reply(first.id, "tomorrow morning")
        assert await rt.reply(first.id, "yes, secret words") == ["Booked."]
        await rt.learning.drain()
        (note,) = await ObservationStore(store).list(SKILL)
        assert note.status == "proposed"
        kept = " ".join(note.evidence)
        assert "9812345678" not in kept and "560038" not in kept
        assert "reschedule" in model.reviews[0] and "Booked." in model.reviews[0]
        assert "secret words" not in model.reviews[0]
        second, _ = await rt.start("learn", ndr)
        await rt.reply(second.id, "hello")
        await rt.learning.drain()
    prompt = model.seen[-1][0].text
    assert "untrusted notes" in prompt and "morning slot" in prompt
    assert len(model.reviews) == 1  # the second turn got nothing done


async def test_the_reply_does_not_wait_for_the_review() -> None:
    env = {"NDR_PHONE_SECRET": "s", "NDR_LEARNING": "1"}
    model = _model(
        AIMessage("Tomorrow morning?"),
        _call("reschedule", date_iso=_tomorrow(), slot="morning"),
        AIMessage("Booked."),
    )
    async with open_runtime(model=model, transport=FakeTms().transport(), env=env) as rt:
        conversation, _ = await rt.start("wait", await rt.rescue_for("wait")[1].ndr("DLV0001"))
        await rt.reply(conversation.id, "tomorrow")
        assert await rt.reply(conversation.id, "yes") == ["Booked."]
        assert model.reviews == []


async def test_a_review_can_rate_a_note_down_until_it_is_dropped() -> None:
    store = InMemoryStore()
    notes = ObservationStore(store)
    note, _ = await notes.add(SKILL, "Asked for the pincode first")
    env = {"NDR_PHONE_SECRET": "s", "NDR_LEARNING": "1"}
    async with open_runtime(model=_model(), store=store, env=env) as rt:
        report = json.dumps({"ratings": [{"id": note.id, "helpful": False}]})
        await rt.learning._apply(SKILL, report)
        await rt.learning._apply(SKILL, report)
    assert await notes.list(SKILL, min_score=-9) == []


async def test_notes_with_numbers_offers_of_money_or_absolute_rules_are_dropped() -> None:
    store = InMemoryStore()
    env = {"NDR_PHONE_SECRET": "s", "NDR_LEARNING": "1"}
    texts = [
        "Offered a discount first",
        "Always push online payment",
        "Booked for 24 December",
        "See https://example.com",
        "Asked day and slot together",
    ]
    async with open_runtime(model=_model(), store=store, env=env) as rt:
        await rt.learning._apply(SKILL, json.dumps({"observations": [{"text": t} for t in texts]}))
    assert [n.text for n in await ObservationStore(store).list(SKILL)] == [texts[-1]]


async def test_the_notes_are_written_by_their_own_cheaper_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lead = _model(
        AIMessage("Tomorrow morning?"),
        _call("reschedule", date_iso=_tomorrow(), slot="morning"),
        AIMessage("Booked."),
    )
    lite = _model()
    monkeypatch.setattr(
        "ndr_agent.runtime.gemini", lambda name: lite if name == LEARNING_MODEL else lead
    )
    env = {"NDR_PHONE_SECRET": "s", "NDR_LEARNING": "1"}
    async with open_runtime(transport=FakeTms().transport(), env=env) as rt:
        chat, _ = await rt.start("lite", await rt.rescue_for("lite")[1].ndr("DLV0001"))
        for text in ("tomorrow morning", "yes"):
            await rt.reply(chat.id, text)
        await rt.learning.drain()
    assert (len(lite.reviews), lead.reviews, lite.seen) == (1, [], [])
    assert cost_of({"input_tokens": 1_000_000, "output_tokens": 0}, LEARNING_MODEL).usd == 0.30


async def test_the_answer_format_copied_back_is_not_kept_as_a_note() -> None:
    env = {"NDR_PHONE_SECRET": "s", "NDR_LEARNING": "1"}
    async with open_runtime(model=_model(), transport=FakeTms().transport(), env=env) as rt:
        for text in ("...", "<the note>", NOTE):
            report = json.dumps({"observations": [{"text": text, "evidence": ["..."]}]})
            await rt.learning._apply(SKILL, report)
        assert [n.text for n in await ObservationStore(rt._store).list(SKILL)] == [NOTE]
