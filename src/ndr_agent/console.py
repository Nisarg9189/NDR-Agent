"""The web routes for the ops console and the customer's chat, and the two built apps.

`/api/ops/*` needs `Authorization: Bearer $NDR_OPS_TOKEN` and exists only when that is set.
`/api/chat/{id}` needs no token: the conversation's long random id is the customer's link, and it
shows only that conversation. Neither returns a phone number or an address field; message text is
what was said.
"""

from __future__ import annotations

import asyncio
import os
import secrets
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ndr_agent.adapters.conversations import Conversation, Message
from ndr_agent.adapters.tms import TmsError
from ndr_agent.brands import BrandRules, BrandSettings
from ndr_agent.costs import Spend
from ndr_agent.harness.privacy import mask_text
from ndr_agent.rescue import MESSAGE_LIMIT
from ndr_agent.stop import is_stop

#: The two apps, each built on its own and served at `/app/<name>/`.
FRONTEND = Path(__file__).parents[2] / "frontend"
APPS = ("chat", "ops")
#: A successful TMS write, by the action it was for.
_BOOKED = frozenset({"tms.reattempt", "tms.address", "tms.payment-mode"})
_RETURNED = "tms.rto"

State = Literal["waiting", "replied", "needs_person", "booked", "returned", "stopped", "closed"]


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


class Inbox(BaseModel):
    metrics: Metrics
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


async def _summary(runtime: Any, conversation: Conversation) -> tuple[Row, list[Message], list]:
    messages = await runtime.conversations.messages(conversation.id)
    started = datetime.fromisoformat(conversation.created_at).timestamp()
    # The timeline belongs to the shipment: leave a later conversation's part to that one.
    replaced = conversation.replaced_at
    ended = datetime.fromisoformat(replaced).timestamp() if replaced else float("inf")
    events = [e for e in await runtime.timeline.read(conversation.awb) if started <= e.at < ended]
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
        handoff="change not confirmed"
        if unsaved
        else (handoffs[-1] if handoffs and state == "needs_person" else ""),
        cost_inr=(spent := runtime.costs.spend(conversation.id)).inr,
        gpu_inr=spent.gpu_inr,
        cost_state=_cost_state(messages, spent.calls),
        customer_messages=sum(m.sender == "customer" for m in messages),
    )
    return row, messages, events


def _unsaved(events: list) -> bool:
    """A change the customer was told we will confirm, and that was not saved since."""
    latest = {e.label: e.text for e in events if e.label.startswith("tms.")}
    return any(e.label == "needs_check" for e in events) or any(
        text.startswith("NOT CONFIRMED") for text in latest.values()
    )


def _cost_state(messages: list[Message], calls: int) -> Literal["recorded", "none", "missing"]:
    if calls:
        return "recorded"
    asked = False
    for message in messages:
        if message.sender == "customer":
            asked = not is_stop(message.text)
        elif message.sender == "agent" and asked:
            return "missing"
    return "none"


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


def add_routes(app: FastAPI, *, ops_token: str | None = None) -> None:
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

    if ops_token:
        _add_ops_routes(app, ops_token, conversation_of)

    for name in APPS:
        if (pages := FRONTEND / name / "dist").is_dir():
            app.mount(f"/app/{name}", StaticFiles(directory=pages, html=True), name=name)


def _add_ops_routes(app: FastAPI, token: str, conversation_of: Any) -> None:
    async def team(authorization: str = Header("")) -> None:
        if not secrets.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
            raise HTTPException(401, "UNAUTHORIZED")

    guard = [Depends(team)]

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
        summaries = await asyncio.gather(
            *(_summary(runtime, c) for c in await runtime.conversations.all())
        )
        contacted = sum(any(m.sender == "agent" for m in messages) for _, messages, _ in summaries)
        rows = sorted((row for row, _, _ in summaries), key=lambda r: r.updated_at, reverse=True)
        rows.sort(key=lambda r: r.state != "needs_person")
        return Inbox(
            metrics=_metrics(rows, contacted, runtime.costs.spend()),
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
