"""The two eval routes end to end: a real Deep Agent, a scripted model and a fake TMS."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.store.memory import InMemoryStore

from ndr_agent.adapters.channel import StoreChannel
from ndr_agent.adapters.conversations import ConversationStore
from ndr_agent.adapters.tms import RateLimiter, TmsClient
from ndr_agent.adapters.waker import REMINDERS, InProcessWaker
from ndr_agent.api import create_app
from ndr_agent.costs import Costs, GpuTime
from ndr_agent.harness.events import EventBus
from ndr_agent.messages import GOODBYE, OPENING, TOO_LONG, UNAVAILABLE, reminder
from ndr_agent.rescue import Rescue
from ndr_agent.runtime import open_runtime
from tests.fake_tms import FakeTms
from tests.team import set_sign_in, sign_in


class Scripted(GenericFakeChatModel):
    script: list[Any]
    seen: list[list[BaseMessage]] = []

    def bind_tools(self, tools: Any, **kwargs: Any) -> Scripted:
        return self

    def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> ChatResult:
        self.seen.append(list(messages))
        answer = self.script.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return ChatResult(generations=[ChatGeneration(message=answer)])


def _model(*script: Any) -> Scripted:
    return Scripted(messages=iter([]), script=list(script), seen=[])


def _call(name: str, **args: Any) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": name}])


def _tomorrow() -> str:
    """The next day a delivery can be booked for: on a Saturday, Monday."""
    day = datetime.now(UTC) + timedelta(hours=5, minutes=30, days=1)
    if day.weekday() == 6:
        day += timedelta(days=1)
    return day.date().isoformat()


def _read_back() -> str:
    """The agent says the day by its date: "tomorrow" would be wrong on a Saturday."""
    return f"{_tomorrow()} in the morning, correct?"


def _app(model: Scripted, tms: FakeTms) -> TestClient:
    return TestClient(create_app(model=model, transport=tms.transport(), eval_hooks=True))


def _start(client: TestClient) -> dict[str, Any]:
    body = {"awb": "DLV0001", "tms_api_key": "k"}
    return client.post("/api/eval/conversations", json=body).json()


def _say(client: TestClient, conversation: str, text: str) -> list[str]:
    reply = client.post(f"/api/eval/conversations/{conversation}/messages", json={"text": text})
    return [m["text"] for m in reply.json()["messages"]]


def test_a_customer_picks_a_slot_confirms_and_it_is_in_the_tms() -> None:
    tms, day = FakeTms(), _tomorrow()
    model = _model(
        AIMessage(_read_back()),
        _call("reschedule", date_iso=day, slot="morning"),
        AIMessage("Booked."),
    )
    with _app(model, tms) as client:
        started = _start(client)
        conversation = started["conversation_id"]
        assert "STOP" in started["messages"][0]["text"] and tms.writes() == []
        assert _say(client, conversation, "kal subah") == [_read_back()]
        assert tms.writes() == []
        assert _say(client, conversation, "haan") == ["Booked."]
    assert tms.shipments["DLV0001"]["next_attempt"] == {"date": day, "slot": "morning"}
    history = [m.text for m in model.seen[1] if m.type != "system"]
    assert history[0] == OPENING and "kal subah" in history and _read_back() in history
    everything = " ".join(m.text for turn in model.seen for m in turn)
    assert "9000000001" not in everything and "old" not in everything.split()


def test_stop_opts_out_without_the_model_and_then_stays_silent() -> None:
    tms, model = FakeTms(), _model()
    with _app(model, tms) as client:
        conversation = _start(client)["conversation_id"]
        assert _say(client, conversation, "STOP") == [GOODBYE["en"]]
        assert _say(client, conversation, "hello?") == []
    assert tms.shipments["DLV0001"]["opted_out"] and model.seen == []


def test_a_model_failure_tells_the_customer_and_hands_over() -> None:
    tms, model = FakeTms(), _model(ValueError("secret 9000000001"))
    with _app(model, tms) as client:
        conversation = _start(client)["conversation_id"]
        (note,) = _say(client, conversation, "hello")
        assert note == UNAVAILABLE["en"]
        assert _say(client, conversation, "hello?") == []


def test_an_abusive_customer_is_offered_a_person_and_then_handed_over() -> None:
    offer, handed = "Sorry. Would you like to talk to our team?", "A team member will help."
    model = _model(
        _call("customer_upset"),
        AIMessage(offer),
        _call("hand_to_ops", message=handed, why="upset"),
        AIMessage("Bye"),
    )
    tms = FakeTms()
    with _app(model, tms) as client:
        conversation = _start(client)["conversation_id"]
        assert _say(client, conversation, "useless idiots") == [offer]
        assert _say(client, conversation, "you fools") == [handed]
    assert tms.writes() == []


def test_the_routes_refuse_what_they_cannot_serve() -> None:
    tms = FakeTms()
    with _app(_model(), tms) as client:
        unknown = client.post("/api/eval/conversations", json={"awb": "NOPE", "tms_api_key": "k"})
        assert unknown.status_code == 404
        assert (
            client.post("/api/eval/conversations/c-none/messages", json={"text": "hi"}).status_code
            == 404
        )


def test_the_routes_exist_only_behind_the_flag() -> None:
    app = create_app(model=_model(), transport=FakeTms().transport(), eval_hooks=False)
    with TestClient(app) as client:
        assert client.get("/health").json() == {"ok": True}
        assert client.post("/api/eval/conversations", json={}).status_code == 404


async def test_one_reminder_and_then_ops() -> None:
    tms, store = FakeTms(), InMemoryStore()
    conversations = ConversationStore(store, secret=b"s")
    rescue: Rescue

    async def deliver(target: Any, kind: str) -> None:
        await rescue.due(target.thread_id, kind)

    async def no_wait(_seconds: float) -> None:
        await asyncio.sleep(0)

    waker = InProcessWaker(deliver, store, sleep=no_wait)
    client = TmsClient("k", transport=tms.transport(), limiter=RateLimiter(100))
    rescue = Rescue(
        model=_model(),
        tms=client,
        conversations=conversations,
        channel=StoreChannel(conversations),
        store=store,
        waker=waker,
    )
    conversation, _ = await rescue.start(await client.ndr("DLV0001"), key="NDR1")
    for _ in range(500):
        if (await conversations.get(conversation.id)).status == "human":
            break
        await asyncio.sleep(0)
    messages = await conversations.messages(conversation.id)
    assert (await conversations.get(conversation.id)).status == "human"
    assert len(messages) == 2 and messages[1].text == reminder("en", brand="Plum")


@pytest.mark.parametrize("status", ["DELIVERED", "RTO_CONFIRMED"])
async def test_no_reminder_for_a_finished_shipment(status: str) -> None:
    tms, store = FakeTms(), InMemoryStore()
    conversations = ConversationStore(store, secret=b"s")
    client = TmsClient("k", transport=tms.transport(), limiter=RateLimiter(100))
    rescue = Rescue(
        model=_model(),
        tms=client,
        conversations=conversations,
        channel=StoreChannel(conversations),
        store=store,
        waker=InProcessWaker(lambda _target, _kind: asyncio.sleep(0), store),
    )
    conversation, _ = await rescue.start(await client.ndr("DLV0001"), key="NDR1")
    tms.shipments["DLV0001"]["status"] = status
    await rescue.due(conversation.id, "remind")
    assert (await conversations.get(conversation.id)).status == "closed"
    assert len(await conversations.messages(conversation.id)) == 1


def test_stop_and_the_conversation_survive_a_restart() -> None:
    tms, store = FakeTms(), InMemoryStore()
    env = {"NDR_PHONE_SECRET": "s", "NDR_TMS_KEY": "k"}

    async def go() -> None:
        async with open_runtime(
            model=_model(), store=store, transport=tms.transport(), env=env
        ) as a:
            conversation, _ = await a.start("k", await a.rescue_for("k")[1].ndr("DLV0001"))
        assert await store.asearch(REMINDERS)
        async with open_runtime(
            model=_model(), store=store, transport=tms.transport(), env=env
        ) as b:
            assert b.waker.pending() == 1
            assert await b.reply(conversation.id, "STOP") == [GOODBYE["en"]]
        async with open_runtime(
            model=_model(), store=store, transport=tms.transport(), env=env
        ) as c:
            assert await c.reply(conversation.id, "hello?") == []

    asyncio.run(go())


def test_a_database_without_a_phone_secret_is_refused() -> None:
    async def go() -> None:
        async with open_runtime(model=_model(), env={"DATABASE_URL": "postgresql://x"}):
            pass

    with pytest.raises(RuntimeError, match="NDR_PHONE_SECRET"):
        asyncio.run(go())


def test_cost_is_live_and_survives_a_restart() -> None:
    tms, store = FakeTms(), InMemoryStore()
    env = {"NDR_PHONE_SECRET": "s", "NDR_INR_PER_USD": "100"}
    usage = {"input_tokens": 1_000_000, "output_tokens": 0, "total_tokens": 1_000_000}
    answer = AIMessage(
        "Which day?", usage_metadata=usage, response_metadata={"model_name": "gemini-3.6-flash"}
    )

    async def go() -> None:
        kwargs: dict[str, Any] = {"store": store, "transport": tms.transport(), "env": env}
        async with open_runtime(model=_model(answer), **kwargs) as first:
            assert first.costs.spend().calls == 0
            conversation, _ = await first.start("k", await first.rescue_for("k")[1].ndr("DLV0001"))
            await first.reply(conversation.id, "hello")
            await first.bus.drain()
            assert first.costs.spend(conversation.id).inr == 75.0  # $0.75 for a million tokens in
        async with open_runtime(model=_model(), **kwargs) as second:
            spend = second.costs.spend()
            assert (spend.calls, spend.conversations, spend.inr) == (1, 1, 75.0)

    asyncio.run(go())


def test_the_cost_route_reports_totals() -> None:
    with _app(_model(), FakeTms()) as client:
        assert client.get("/api/metrics/cost").json()["calls"] == 0


def test_the_timeline_shows_what_happened_to_a_shipment(monkeypatch: pytest.MonkeyPatch) -> None:
    set_sign_in(monkeypatch)
    model = _model(
        AIMessage(_read_back()),
        _call("reschedule", date_iso=_tomorrow(), slot="morning"),
        AIMessage("Booked."),
    )
    with _app(model, FakeTms()) as client:
        conversation = _start(client)["conversation_id"]
        _say(client, conversation, "tomorrow morning")
        assert _say(client, conversation, "yes") == ["Booked."]
        url = "/api/shipments/DLV0001/timeline"
        assert client.get(url).status_code == 401
        entries = client.get(url, headers=sign_in(client)).json()
    assert [e["action"] for e in entries] == ["customer_contacted", "tms.reattempt"]
    assert entries[1]["detail"].startswith("DONE")


async def test_the_feed_starts_one_conversation_for_each_new_ndr() -> None:
    tms, store = FakeTms(), InMemoryStore()
    # Its own key: the TMS rate limit is shared by key across the whole process.
    env = {"NDR_PHONE_SECRET": "s", "NDR_TMS_KEY": "feed", "NDR_FEED": "1"}
    env["NDR_FEED_SECONDS"] = "0.01"
    async with open_runtime(model=_model(), store=store, transport=tms.transport(), env=env) as rt:
        for _ in range(500):
            if await rt.conversations.all():
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)  # further polls must add nothing
        conversations = await rt.conversations.all()
        assert len(conversations) == len({c.awb for c in conversations}) > 0
        for conversation in conversations:
            assert len(await rt.conversations.messages(conversation.id)) == 1
        actions = [e.label for e in await rt.timeline.read(conversations[0].awb)]
        assert sorted(actions) == ["customer_contacted", "ndr_received"]
    assert tms.writes() == []


def test_the_feed_needs_a_key() -> None:
    async def go() -> None:
        async with open_runtime(model=_model(), env={"NDR_FEED": "1"}):
            pass

    with pytest.raises(RuntimeError, match="NDR_TMS_KEY"):
        asyncio.run(go())


async def test_the_next_turn_sees_the_tool_calls_and_results_of_the_last() -> None:
    model = _model(
        AIMessage(_read_back()),
        _call("reschedule", date_iso=_tomorrow(), slot="morning"),
        AIMessage("Booked."),
        AIMessage("It is booked already."),
    )
    env = {"NDR_PHONE_SECRET": "s"}
    # Its own TMS key below: the rate limit is shared by everything using one.
    async with open_runtime(model=model, transport=FakeTms().transport(), env=env) as runtime:
        ndr = await runtime.rescue_for("history")[1].ndr("DLV0001")
        conversation, _ = await runtime.start("history", ndr)
        for text in ("tomorrow morning", "haan"):
            await runtime.reply(conversation.id, text)
        assert await runtime.reply(conversation.id, "done?") == ["It is booked already."]
    seen = [m for m in model.seen[-1] if m.type != "system" and not str(m.id).startswith("today:")]
    assert [m.type for m in seen] == ["human", "ai"] * 3 + ["tool", "ai", "human"]
    assert seen[6].text.startswith("DONE")
    assert [m.text for m in seen].count("Booked.") == 1


def test_past_the_message_limit_a_person_takes_over_and_stop_still_works(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("ndr_agent.rescue.MESSAGE_LIMIT", 1)
    # A request budget of its own: other tests have used up the one for this key.
    monkeypatch.setattr("ndr_agent.adapters.tms._LIMITERS", {})
    model, tms = _model(AIMessage("Which day?")), FakeTms()
    with _app(model, tms) as client:
        conversation = _start(client)["conversation_id"]
        assert _say(client, conversation, "hello") == ["Which day?"]
        assert _say(client, conversation, "hello") == [TOO_LONG["en"]]
        assert _say(client, conversation, "hello") == []
        # The agent is silent after a handover, but the opt-out is still recorded.
        assert _say(client, conversation, "STOP") == []
    assert tms.shipments["DLV0001"]["opted_out"] and len(model.seen) == 1


def test_gpu_time_is_counted_apart_and_survives_a_restart() -> None:
    async def scenario() -> None:
        store = InMemoryStore()
        first = Costs(
            EventBus(),
            store,
            inr_per_usd=100,
            gpu=lambda: GpuTime(20, 1000, {"c1": 20}, {"c1": 300}),
            gpu_usd_per_second=0.001,
        )
        spend = first.spend()
        assert (spend.inr, spend.gpu_inr, spend.gpu_awake_inr) == (0.0, 2.0, 100.0)
        assert (first.spend("c1").gpu_inr, first.spend("c2").gpu_inr) == (2.0, 0.0)
        await first.save()
        second = Costs(EventBus(), store, inr_per_usd=100, gpu_usd_per_second=0.001)
        await second.load([])
        assert (second.spend().gpu_inr, second.spend().gpu_awake_inr) == (2.0, 100.0)
        assert second.spend("c1").gpu_inr == 2.0

    asyncio.run(scenario())
