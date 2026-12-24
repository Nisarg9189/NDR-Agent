"""The web app: a health check, the inbox and chat pages (see `console`), and the competition's
test hooks when `NDR_EVAL_HOOKS=1`.

Run with `uvicorn ndr_agent.api:create_app --factory`. A caller's TMS key is held in memory only,
for the conversations it started, and never logged. Where state is kept: see `runtime`.
"""

from __future__ import annotations

import os
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Header, HTTPException
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from ndr_agent.adapters.tms import TmsRefused, TmsUnavailable
from ndr_agent.console import add_routes
from ndr_agent.costs import Spend
from ndr_agent.harness.privacy import mask
from ndr_agent.runtime import Runtime, open_runtime


class Entry(BaseModel):
    at: float
    action: str
    detail: str


class Start(BaseModel):
    awb: str = Field(min_length=1, max_length=40)
    tms_api_key: str = Field(min_length=1, max_length=200)


class Incoming(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class Text(BaseModel):
    text: str


class Sent(BaseModel):
    messages: list[Text]


class Started(Sent):
    conversation_id: str


def create_app(
    *,
    model: BaseChatModel | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    eval_hooks: bool | None = None,
    store: Any | None = None,
) -> FastAPI:
    """`model`, `transport` and `store` replace Gemini, the TMS and Postgres in tests."""
    if eval_hooks is None:
        eval_hooks = os.environ.get("NDR_EVAL_HOOKS") == "1"

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with open_runtime(model=model, store=store, transport=transport) as runtime:
            app.state.runtime = runtime
            yield

    app = FastAPI(title="NDR Agent", lifespan=lifespan, docs_url=None, redoc_url=None)

    @app.get("/health")
    async def health() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/api/metrics/cost", response_model=Spend)
    async def cost() -> Spend:
        """Totals only: no ids and nothing about a customer."""
        return app.state.runtime.costs.spend()

    ops_token = os.environ.get("NDR_OPS_TOKEN")
    add_routes(app, ops_token=ops_token)
    if ops_token:

        @app.get("/api/shipments/{awb}/timeline")
        async def timeline(awb: str, authorization: str = Header("")) -> list[Entry]:
            if not secrets.compare_digest(authorization.encode(), f"Bearer {ops_token}".encode()):
                raise HTTPException(401, "UNAUTHORIZED")
            events = await app.state.runtime.timeline.read(awb)
            return [Entry(at=e.at, action=e.label, detail=mask(e.text)) for e in events]

    if not eval_hooks:
        return app

    @app.post("/api/eval/conversations", response_model=Started)
    async def start(body: Start) -> Started:
        runtime: Runtime = app.state.runtime
        _rescue, tms = runtime.rescue_for(body.tms_api_key)
        try:
            ndr = await tms.ndr(body.awb)
        except TmsRefused as refused:
            raise HTTPException(refused.status, refused.code) from None
        except TmsUnavailable:
            raise HTTPException(503, "TMS_UNAVAILABLE") from None
        if ndr is None:
            raise HTTPException(404, "NO_NDR")
        conversation, texts = await runtime.start(body.tms_api_key, ndr)
        runtime.wake_masker(conversation.id)
        return Started(conversation_id=conversation.id, messages=[Text(text=t) for t in texts])

    @app.post("/api/eval/conversations/{conversation_id}/messages", response_model=Sent)
    async def message(
        conversation_id: str, body: Incoming, idempotency_key: str = Header("", max_length=100)
    ) -> Sent:
        try:
            texts = await app.state.runtime.reply(
                conversation_id, body.text, message_id=idempotency_key
            )
        except KeyError:
            raise HTTPException(404, "NO_CONVERSATION") from None
        return Sent(messages=[Text(text=t) for t in texts])

    return app
