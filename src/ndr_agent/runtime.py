"""Everything a running NDR agent is made of, built in one place.

With `DATABASE_URL` set, conversations, opt-outs and reminders are kept in Postgres and survive a
restart; without it they are in memory. A caller's TMS key is never stored, so after a restart a
conversation is served with `NDR_TMS_KEY`, when that is set. Run one process: the locks and the
reminder timers do not reach a second one.
"""

from __future__ import annotations

import asyncio
import logging
import os
import secrets
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager, nullcontext
from typing import Any

import httpx
from langchain_core.language_models import BaseChatModel
from langgraph.store.memory import InMemoryStore

from ndr_agent.adapters.channel import StoreChannel
from ndr_agent.adapters.conversations import Conversation, ConversationStore
from ndr_agent.adapters.feed import NdrFeedSource
from ndr_agent.adapters.tms import SANDBOX_URL, TmsClient
from ndr_agent.adapters.waker import InProcessWaker
from ndr_agent.costs import INR_PER_USD, Costs
from ndr_agent.harness import events as ev
from ndr_agent.harness.protocols import WakeTarget
from ndr_agent.harness.watch import LineParser, WatchRunner
from ndr_agent.lead import DEFAULT_MODEL, gemini
from ndr_agent.redact import AddressRedactor, Span
from ndr_agent.rescue import Rescue
from ndr_agent.timeline import Timeline

_LOGGER = logging.getLogger(__name__)

#: One poll reads every open NDR at the TMS's rate limit (2,000 took three minutes), then opens the
#: new conversations.
FEED_READ_SECONDS = 900.0
FEED_STALL_SECONDS = 1500.0


@asynccontextmanager
async def open_store(database_url: str | None) -> AsyncIterator[Any]:
    """The LangGraph store: Postgres for a URL, memory without one."""
    if not database_url:
        _LOGGER.warning("[runtime] no DATABASE_URL: a restart forgets opt-outs and reminders")
        yield InMemoryStore()
        return
    from langgraph.store.postgres.aio import AsyncPostgresStore
    from psycopg_pool import AsyncConnectionPool

    # `check` replaces a connection the database dropped, before a request fails on it.
    pool = {"min_size": 1, "max_size": 5, "check": AsyncConnectionPool.check_connection}
    async with AsyncPostgresStore.from_conn_string(database_url, pool_config=pool) as store:
        await store.setup()
        yield store


class Runtime:
    """One store, channel and waker, and one `Rescue` per TMS key."""

    def __init__(
        self,
        *,
        model: BaseChatModel,
        store: Any,
        secret: bytes,
        tms_url: str = SANDBOX_URL,
        tms_key: str = "",
        transport: httpx.AsyncBaseTransport | None = None,
        inr_per_usd: float = INR_PER_USD,
        redact: Callable[[str], list[Span]] | None = None,
    ) -> None:
        self._model = model
        self._redact = redact
        self.bus = ev.EventBus()
        self.costs = Costs(self.bus, store, inr_per_usd=inr_per_usd)
        self.timeline = Timeline(self.bus, store)
        self._watches = WatchRunner(read_timeout_seconds=FEED_READ_SECONDS)
        self._feed_watch: str | None = None
        self._store = store
        self._tms_url = tms_url
        self._tms_key = tms_key
        self._transport = transport
        self.conversations = ConversationStore(store, secret=secret)
        self.channel = StoreChannel(self.conversations)
        self.waker = InProcessWaker(self._deliver, store)
        self._rescues: dict[str, tuple[Rescue, TmsClient]] = {}
        #: Which rescue, and so which TMS key, each conversation belongs to.
        self._owners: dict[str, Rescue] = {}

    def rescue_for(self, api_key: str) -> tuple[Rescue, TmsClient]:
        if api_key not in self._rescues:
            tms = TmsClient(api_key, base_url=self._tms_url, transport=self._transport)
            rescue = Rescue(
                model=self._model,
                tms=tms,
                conversations=self.conversations,
                channel=self.channel,
                store=self._store,
                waker=self.waker,
                bus=self.bus,
                note=self.timeline.note,
                redact=self._redact,
            )
            self._rescues[api_key] = (rescue, tms)
        return self._rescues[api_key]

    async def start(
        self, api_key: str, ndr: Mapping[str, Any], *, key: str | None = None
    ) -> tuple[Conversation, list[str]]:
        """With `key` (the NDR's id), starting twice gives one conversation and one message."""
        rescue, _tms = self.rescue_for(api_key)
        conversation, texts = await rescue.start(ndr, key=key)
        self._owners[conversation.id] = rescue
        return conversation, texts

    async def reply(self, conversation_id: str, text: str) -> list[str]:
        """Raises `KeyError` for a conversation this runtime cannot serve."""
        rescue = self._owners.get(conversation_id)
        if rescue is None:
            if not self._tms_key:
                raise KeyError(conversation_id)
            await self.conversations.get(conversation_id)
            rescue = self._owners[conversation_id] = self.rescue_for(self._tms_key)[0]
        return await rescue.reply(conversation_id, text)

    async def _deliver(self, target: WakeTarget, kind: str) -> None:
        # A reminder and a hand-over never call the TMS, so one restored without its owner is
        # still delivered.
        rescue = self._owners.get(target.thread_id)
        rescue = rescue or self.rescue_for(self._tms_key or "unset")[0]
        await rescue.due(target.thread_id, kind)

    def watch_feed(self, *, poll_seconds: float) -> None:
        """Poll the TMS and start a conversation for each new NDR, until `aclose`."""
        if not self._tms_key:
            raise RuntimeError("the NDR feed needs NDR_TMS_KEY")
        _rescue, tms = self.rescue_for(self._tms_key)

        async def on_new(ndr: Mapping[str, Any]) -> None:
            await self.start(self._tms_key, ndr, key=str(ndr["ndr_id"]))

        self._feed_watch = self._watches.start(
            "ndr-feed",
            label="NDR feed",
            source=NdrFeedSource(tms, self._store, on_new, bus=self.bus),
            parser=LineParser(),
            poll_seconds=poll_seconds,
            stall_seconds=FEED_STALL_SECONDS,
            bus=self.bus,
        )

    async def aclose(self) -> None:
        record = self._watches.get(self._feed_watch) if self._feed_watch else None
        if record is not None and record.handle is not None:
            record.handle.cancel()
            await asyncio.gather(record.handle, return_exceptions=True)
        await self.waker.aclose()
        await self.bus.drain()  # usage still being written
        for _rescue, tms in self._rescues.values():
            await tms.aclose()


@asynccontextmanager
async def open_runtime(
    *,
    model: BaseChatModel | None = None,
    store: Any | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    env: Mapping[str, str] = os.environ,
) -> AsyncIterator[Runtime]:
    """Build from the environment and restore reminders. `model`, `store` and `transport` replace
    Gemini, Postgres and the TMS in tests."""
    database_url = env.get("DATABASE_URL")
    secret = env.get("NDR_PHONE_SECRET", "").encode()
    if not secret:
        # A new secret would hash every phone differently and forget who said STOP.
        if database_url:
            raise RuntimeError("set NDR_PHONE_SECRET when DATABASE_URL is set")
        secret = secrets.token_bytes(32)
    model = model or gemini(env.get("NDR_MODEL", DEFAULT_MODEL))
    # Loaded before serving: a missing file or package stops the start, not one customer's turn.
    folder = env.get("NDR_PII_MODEL")
    redact = AddressRedactor(folder) if folder else None
    async with open_store(database_url) if store is None else nullcontext(store) as opened:
        runtime = Runtime(
            model=model,
            store=opened,
            secret=secret,
            tms_url=env.get("NDR_TMS_URL", SANDBOX_URL),
            tms_key=env.get("NDR_TMS_KEY", ""),
            transport=transport,
            inr_per_usd=float(env.get("NDR_INR_PER_USD") or INR_PER_USD),
            redact=redact,
        )
        await runtime.costs.load([c.id for c in await runtime.conversations.all()])
        await runtime.waker.restore()
        if env.get("NDR_FEED") == "1":
            runtime.watch_feed(poll_seconds=float(env.get("NDR_FEED_SECONDS") or 300))
        try:
            yield runtime
        finally:
            await runtime.aclose()
