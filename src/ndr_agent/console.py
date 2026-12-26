"""The web routes for the ops console and the customer's chat, and the two built apps.

`/api/ops/*` exists only when `NDR_OPS_EMAIL` and `NDR_OPS_PASSWORD` are set. `sign-in` swaps those
for a pass, and the rest needs `Authorization: Bearer <pass>` (see `signin`).
`/api/chat/{id}` needs no token: the conversation's long random id is the customer's link, and it
shows only that conversation. Neither returns a phone number or an address field; message text is
what was said.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ndr_agent.adapters.conversations import Conversation, Message
from ndr_agent.adapters.tms import TmsError
from ndr_agent.brands import BrandRules, BrandSettings
from ndr_agent.changes import NOT_CONFIRMED, ROUTE, STILL_TRYING, TeamChange
from ndr_agent.costs import Spend
from ndr_agent.demo import DemoStatus
from ndr_agent.harness.privacy import mask_text
from ndr_agent.rescue import MESSAGE_LIMIT
from ndr_agent.signin import SignIn, TooManyTries
from ndr_agent.stop import is_stop

#: The two apps, each built on its own and served at `/app/<name>/`.
FRONTEND = Path(__file__).parents[2] / "frontend"
APPS = ("chat", "ops")
#: A successful TMS write, by the action it was for.
_BOOKED = frozenset({"tms.reattempt", "tms.address", "tms.payment-mode"})
_RETURNED = "tms.rto"
READS_AT_ONCE = 20

State = Literal["waiting", "replied", "needs_person", "booked", "returned", "stopped", "closed"]


class Credentials(BaseModel):
    email: str = Field(max_length=200)
    password: str = Field(max_length=200)


class Pass(BaseModel):
    token: str


class Words(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class Line(BaseModel):
    seq: int
    sender: str
    text: str
    at: str


class Row(BaseModel):
    id: str
    awb: str
    brand: str
    reason_code: str
    language: str
    status: str
    state: State
    #: What the TMS was told, kept even when a person takes the chat over afterwards.
    outcome: Literal["booked", "returned"] | None = None
    created_at: str
    updated_at: str
    resolved_after_seconds: float | None = None
    #: Why a person has it, from the timeline; empty unless it needs one.
    handoff: str = ""
    cost_inr: float = 0.0
    #: The masking GPU while answering, which `cost_inr` leaves out.
    gpu_inr: float = 0.0
    #: "none": no model was needed, as for STOP. "missing": it answered, but no usage was saved.
    cost_state: Literal["recorded", "none", "missing"] = "recorded"
    customer_messages: int = 0
    #: Part of the live demo, which the metrics leave out; `scripted` if no person plays the customer.
    demo: bool = False
    scripted: bool = False


class Metrics(BaseModel):
    contacted: int
    resolved: int
    rescued_percent: float
    minutes_to_resolve: float | None
    needs_person: int
    cost_inr: float
    #: The masking GPU, which the other costs leave out: while answering, and all the time awake.
    gpu_inr: float
    gpu_awake_inr: float
    #: All model spend over deliveries booked again; `None` until there is one.
    cost_per_rescue_inr: float | None


class DemoView(DemoStatus):
    """What the demo is doing, and what it has done since the last reset."""

    contacted: int = 0
    replied: int = 0
    saved: int = 0
    cost_inr: float = 0.0


class Inbox(BaseModel):
    metrics: Metrics
    demo: DemoView
    conversations: list[Row]
    tms_online: bool | None
    tms_checked_at: float | None


class Shipment(BaseModel):
    """No name, phone or address lines."""

    status: str
    payment_mode: str
    city: str
    next_attempt: str
    message_limit: int


class Action(BaseModel):
    at: float
    action: str
    detail: str


class Detail(BaseModel):
    conversation: Row
    messages: list[Line]
    actions: list[Action]


class Chat(BaseModel):
    awb: str
    brand: str
    reason_code: str
    status: str
    state: State
    messages: list[Line]


def _line(message: Message) -> Line:
    return Line(seq=message.seq, sender=message.sender, text=message.text, at=message.at)


async def _read(runtime: Any, conversation: Conversation) -> tuple[Row, list[Message], list]:
    messages = await runtime.conversations.messages(conversation.id)
    started = datetime.fromisoformat(conversation.created_at).timestamp()
    events = await runtime.timeline.of(conversation)
    state: State = "replied" if any(m.sender == "customer" for m in messages) else "waiting"
    outcome: Literal["booked", "returned"] | None = None
    resolved_after = None
    for event in events:
        done = event.text.startswith("DONE")
        if done and (event.label in _BOOKED or event.label == _RETURNED):
            state = outcome = "returned" if event.label == _RETURNED else "booked"
            resolved_after = resolved_after or event.at - started
    unsaved = conversation.status == "open" and _unsaved(events)
    if conversation.status == "human" or unsaved:
        state = "needs_person"
    elif conversation.status == "closed":
        opted_out = await runtime.conversations.is_opted_out(conversation.id)
        state = "stopped" if opted_out else "closed"
    handoffs = [e.text for e in events if e.label == "handed_to_ops"]
    row = Row(
        id=conversation.id,
        awb=conversation.awb,
        brand=conversation.brand,
        reason_code=conversation.reason_code,
        language=conversation.language,
        status=conversation.status,
        state=state,
        outcome=outcome,
        created_at=conversation.created_at,
        updated_at=messages[-1].at if messages else conversation.created_at,
        resolved_after_seconds=resolved_after,
        handoff=("saving again" if _trying(events) else "change not confirmed")
        if unsaved
        else (handoffs[-1] if handoffs and state == "needs_person" else ""),
        customer_messages=sum(m.sender == "customer" for m in messages),
        demo=conversation.demo,
        scripted=conversation.scripted,
    )
    return row, messages, events


async def _summary(runtime: Any, conversation: Conversation) -> tuple[Row, list[Message], list]:
    row, messages, events = await _read(runtime, conversation)
    spent = runtime.costs.spend(conversation.id)
    return _with_cost(row, spent, _expects_cost(messages)), messages, events


def _with_cost(row: Row, spent: Spend, expected: bool) -> Row:
    state = "recorded" if spent.calls else "missing" if expected else "none"
    return row.model_copy(
        update={"cost_inr": spent.inr, "gpu_inr": spent.gpu_inr, "cost_state": state}
    )


class _Summaries:
    """Every conversation's row, read again only when it changed: the console asks every few
    seconds and there can be thousands. One process writes the store, so its counters are enough."""

    def __init__(self) -> None:
        self._kept: dict[str, tuple[Any, Row, bool, bool]] = {}

    async def all(self, runtime: Any) -> list[tuple[Row, bool]]:
        """Each row, and whether the customer was sent anything."""
        conversations = await runtime.conversations.all()
        await runtime.bus.drain()
        gate = asyncio.Semaphore(READS_AT_ONCE)

        async def one(c: Conversation) -> tuple[Any, Row, bool, bool]:
            # Taken before reading, so a change made meanwhile is picked up the next time.
            version = (runtime.conversations.version(c.id), runtime.timeline.version(c.awb))
            kept = self._kept.get(c.id)
            if kept and kept[0] == version:
                return kept
            async with gate:
                row, messages, _events = await _read(runtime, c)
            sent = any(m.sender == "agent" for m in messages)
            return version, row, sent, _expects_cost(messages)

        read = await asyncio.gather(*(one(c) for c in conversations))
        self._kept = {c.id: kept for c, kept in zip(conversations, read, strict=True)}
        spent = runtime.costs.each(self._kept)
        return [(_with_cost(row, spent[row.id], expected), sent) for _, row, sent, expected in read]


def _for_people(result: str) -> str:
    """Why a change was not saved, without what follows for the model."""
    if result.endswith(STILL_TRYING):
        return (
            "The TMS cannot save this now. We keep trying for up to a day, and the customer gets a "
            "message once it is saved."
        )
    if result == NOT_CONFIRMED:
        return "The TMS has not confirmed this change. Check the shipment before you try again."
    why = result.partition(": ")[2].partition(". ")[0].rstrip(".")
    return f"{why[:1].upper()}{why[1:]}."


def _unsaved(events: list) -> bool:
    """A change the customer was told we will confirm, and that was not saved since."""
    latest: dict[str, str] = {}
    for event in events:
        if event.label.startswith("tms."):
            latest[event.label] = event.text
        elif event.label == "save_dropped":  # they chose something else
            latest.pop(f"tms.{ROUTE[event.text]}", None)
    return any(e.label == "needs_check" for e in events) or any(
        text.startswith("NOT CONFIRMED") for text in latest.values()
    )


def _trying(events: list) -> bool:
    """Whether the app still tries to save it."""
    last = [e.label for e in events if e.label in ("save_later", "save_stopped")]
    return last[-1:] == ["save_later"]


def _expects_cost(messages: list[Message]) -> bool:
    """Whether the agent answered something that takes a model."""
    asked = False
    for message in messages:
        if message.sender == "customer":
            asked = not is_stop(message.text)
        elif message.sender == "agent" and asked:
            return True
    return False


def _metrics(rows: list[Row], contacted: int, spent: Spend) -> Metrics:
    """Rescued means a delivery was booked again, not that the parcel has arrived."""
    times = [r.resolved_after_seconds for r in rows if r.resolved_after_seconds is not None]
    booked = sum(r.outcome == "booked" for r in rows)
    return Metrics(
        contacted=contacted,
        resolved=sum(r.outcome is not None for r in rows),
        rescued_percent=round(100 * booked / contacted, 1) if contacted else 0.0,
        minutes_to_resolve=round(sum(times) / len(times) / 60, 1) if times else None,
        needs_person=sum(r.state == "needs_person" for r in rows),
        cost_inr=round(spent.inr, 2),
        gpu_inr=spent.gpu_inr,
        gpu_awake_inr=round(spent.gpu_awake_inr, 2),
        cost_per_rescue_inr=round(spent.inr / booked, 2) if booked else None,
    )


def team_only(app: FastAPI, signin: SignIn) -> Callable[..., Awaitable[str]]:
    """Lets a request with a valid pass through, and returns the pass."""

    async def team(authorization: str = Header("")) -> str:
        given = authorization.removeprefix("Bearer ")
        if not await signin.allows(app.state.runtime.store, given):
            raise HTTPException(401, "UNAUTHORIZED")
        return given

    return team


def add_routes(app: FastAPI, *, signin: SignIn | None = None) -> None:
    async def conversation_of(conversation_id: str) -> Conversation:
        try:
            return await app.state.runtime.conversations.get(conversation_id)
        except KeyError:
            raise HTTPException(404, "NO_CONVERSATION") from None

    async def chat_view(conversation_id: str) -> Chat:
        conversation = await conversation_of(conversation_id)
        row, messages, _events = await _summary(app.state.runtime, conversation)
        return Chat(
            awb=row.awb,
            brand=row.brand,
            reason_code=row.reason_code,
            status=row.status,
            state=row.state,
            messages=[_line(m) for m in messages],
        )

    @app.get("/api/chat/{conversation_id}")
    async def chat(conversation_id: str) -> Chat:
        return await chat_view(conversation_id)

    @app.post("/api/chat/{conversation_id}/open", status_code=204)
    async def opened(conversation_id: str) -> None:
        """The customer's page was opened, so a message is likely."""
        if (await conversation_of(conversation_id)).status == "open":
            app.state.runtime.wake_masker(conversation_id)

    @app.post("/api/chat/{conversation_id}/messages")
    async def say(
        conversation_id: str, body: Words, idempotency_key: str = Header("", max_length=100)
    ) -> Chat:
        await conversation_of(conversation_id)
        try:
            await app.state.runtime.reply(conversation_id, body.text, message_id=idempotency_key)
        except KeyError:
            raise HTTPException(409, "NOT_SERVED") from None
        return await chat_view(conversation_id)

    if signin:
        _add_ops_routes(app, signin, conversation_of)

    for name in APPS:
        if (pages := FRONTEND / name / "dist").is_dir():
            app.mount(f"/app/{name}", StaticFiles(directory=pages, html=True), name=name)


def _add_ops_routes(app: FastAPI, signin: SignIn, conversation_of: Any) -> None:
    team = team_only(app, signin)
    guard = [Depends(team)]

    @app.post("/api/ops/sign-in")
    async def sign_in(body: Credentials, request: Request) -> Pass:
        address = request.client.host if request.client else ""
        try:
            given = await signin.enter(
                app.state.runtime.store, body.email, body.password, address=address
            )
        except TooManyTries:
            raise HTTPException(429, "TOO_MANY_TRIES") from None
        if given is None:
            raise HTTPException(401, "WRONG_SIGN_IN")
        return Pass(token=given)

    @app.post("/api/ops/sign-out", status_code=204)
    async def sign_out(given: str = Depends(team)) -> None:
        await signin.leave(app.state.runtime.store, given)

    summaries = _Summaries()

    async def detail(conversation_id: str) -> Detail:
        conversation = await conversation_of(conversation_id)
        row, messages, events = await _summary(app.state.runtime, conversation)
        return Detail(
            conversation=row,
            messages=[_line(m) for m in messages],
            actions=[Action(at=e.at, action=e.label, detail=mask_text(e.text)) for e in events],
        )

    @app.get("/api/ops/conversations", dependencies=guard)
    async def inbox() -> Inbox:
        runtime = app.state.runtime
        read = await summaries.all(runtime)
        rows = sorted((row for row, _ in read), key=lambda r: r.updated_at, reverse=True)
        rows.sort(key=lambda r: r.state != "needs_person")
        demo = [r for r in rows if r.demo]
        contacted = sum(sent for row, sent in read if not row.demo)
        return Inbox(
            metrics=_metrics(
                [r for r in rows if not r.demo],
                contacted,
                runtime.costs.without(r.id for r in demo),
            ),
            demo=DemoView(
                **runtime.demo.status.model_dump(),
                contacted=sum(sent for row, sent in read if row.demo),
                replied=sum(r.customer_messages > 0 for r in demo),
                saved=sum(r.outcome is not None for r in demo),
                cost_inr=round(sum(r.cost_inr for r in demo), 2),
            ),
            conversations=rows,
            tms_online=runtime.tms_online(),
            tms_checked_at=runtime.tms_checked_at(),
        )

    @app.get("/api/ops/conversations/{conversation_id}", dependencies=guard)
    async def one(conversation_id: str) -> Detail:
        return await detail(conversation_id)

    @app.post("/api/ops/conversations/{conversation_id}/takeover", dependencies=guard)
    async def take_over(conversation_id: str) -> Detail:
        await conversation_of(conversation_id)
        await app.state.runtime.take_over(conversation_id)
        return await detail(conversation_id)

    @app.post("/api/ops/conversations/{conversation_id}/hand-back", dependencies=guard)
    async def hand_back(conversation_id: str) -> Detail:
        """The agent goes on, and first answers a message that is still waiting."""
        await conversation_of(conversation_id)
        try:
            if not await app.state.runtime.hand_back(conversation_id):
                raise HTTPException(409, "MESSAGE_LIMIT")
        except KeyError:
            raise HTTPException(409, "NOT_SERVED") from None
        return await detail(conversation_id)

    @app.post("/api/ops/conversations/{conversation_id}/change", dependencies=guard)
    async def change(conversation_id: str, body: TeamChange) -> Detail:
        """A change by a person. What went wrong is given in words for them to read."""
        await conversation_of(conversation_id)
        try:
            result = await app.state.runtime.change(conversation_id, body)
        except PermissionError:
            raise HTTPException(409, "TAKE_OVER_FIRST") from None
        except KeyError:
            raise HTTPException(409, "NOT_SERVED") from None
        if not result.startswith("DONE"):
            raise HTTPException(422, _for_people(result))
        return await detail(conversation_id)

    @app.post("/api/ops/conversations/{conversation_id}/close", dependencies=guard)
    async def close(conversation_id: str) -> Detail:
        await conversation_of(conversation_id)
        await app.state.runtime.close(conversation_id)
        return await detail(conversation_id)

    @app.get("/api/ops/conversations/{conversation_id}/shipment", dependencies=guard)
    async def shipment(conversation_id: str) -> Shipment:
        conversation = await conversation_of(conversation_id)
        try:
            found = await app.state.runtime.shipment(conversation)
        except (KeyError, TmsError):
            raise HTTPException(503, "TMS_UNAVAILABLE") from None
        attempt = found.get("next_attempt") or {}
        return Shipment(
            status=str(found.get("status") or ""),
            payment_mode=str(found.get("payment_mode") or ""),
            city=str((found.get("address") or {}).get("city") or ""),
            next_attempt=" ".join(str(attempt.get(k) or "") for k in ("date", "slot")).strip(),
            message_limit=MESSAGE_LIMIT,
        )

    @app.post("/api/ops/conversations/{conversation_id}/messages", dependencies=guard)
    async def ops_say(conversation_id: str, body: Words) -> Detail:
        conversation = await conversation_of(conversation_id)
        if conversation.status != "human":
            raise HTTPException(409, "TAKE_OVER_FIRST")
        if not await app.state.runtime.ops_say(conversation_id, body.text):
            raise HTTPException(409, "OPTED_OUT")
        return await detail(conversation_id)

    @app.get("/api/ops/brands", dependencies=guard)
    async def brands() -> list[BrandSettings]:
        runtime = app.state.runtime
        return await runtime.brands.all(c.brand for c in await runtime.conversations.all())

    async def known(name: str) -> str:
        if name not in {b.name for b in await brands()}:
            raise HTTPException(404, "NO_BRAND")
        return name

    # `:path`, as a brand's name may hold a slash.
    @app.put("/api/ops/brands/{name:path}", dependencies=guard)
    async def save_brand(name: str, rules: BrandRules) -> BrandSettings:
        """Followed from the next customer message on, in open chats too."""
        return await app.state.runtime.brands.save(await known(name), rules)

    @app.delete("/api/ops/brands/{name:path}", dependencies=guard)
    async def reset_brand(name: str) -> BrandSettings:
        return await app.state.runtime.brands.reset(await known(name))

    @app.post("/api/ops/open", dependencies=guard, status_code=204)
    async def opened() -> None:
        """The console was opened, so someone may try a chat."""
        app.state.runtime.wake_masker()

    @app.post("/api/ops/live-demo/{action}", dependencies=guard, status_code=202)
    async def live_demo(action: Literal["poll", "stop", "play", "reset"]) -> DemoStatus:
        """Each runs in the background; `/api/ops/conversations` shows how far it is."""
        demo = app.state.runtime.demo
        if not demo.status.available:
            raise HTTPException(409, "NO_TMS_KEY")
        if action == "stop":
            await demo.stop()
        elif action == "play":
            demo.play()
        elif action == "reset":
            demo.reset()
        else:
            demo.poll()
        return demo.status

    @app.post("/api/ops/demo", dependencies=guard)
    async def demo() -> Row:
        """Open a chat for the next failed delivery that has none, to try the agent with."""
        try:
            conversation = await app.state.runtime.start_next(os.environ.get("NDR_TMS_KEY", ""))
        except TmsError:
            raise HTTPException(503, "TMS_UNAVAILABLE") from None
        if conversation is None:
            raise HTTPException(409, "NOTHING_TO_START")
        row, _messages, _events = await _summary(app.state.runtime, conversation)
        return row
