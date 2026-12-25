"""What was said to each customer, and who must not be messaged.

A conversation holds no phone number: only a keyed hash of it, which is enough to honour `STOP`
across every shipment the customer has. The key matters, since a plain hash of a ten-digit number
is easy to reverse. Message text is kept as written, for the ops console: mask it before it goes
into a prompt or a log.

One process writes a store: the per-conversation locks do not reach a second one.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import re
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from typing import Any, Literal

CONVERSATIONS = ("ndr", "conversations")
MESSAGES = ("ndr", "messages")
#: The caller's key (an NDR id) to the conversation it started.
STARTED = ("ndr", "started")
#: An AWB to its latest conversation, and the NDR that one is about.
CURRENT = ("ndr", "current")
OPTED_OUT = ("ndr", "opted_out")
_PAGE = 500

Sender = Literal["agent", "customer", "ops"]
#: `open`: the agent answers. `human`: ops took over. `closed`: finished.
Status = Literal["open", "human", "closed"]


@dataclass(frozen=True)
class Conversation:
    id: str
    awb: str
    brand: str
    reason_code: str
    customer: str
    language: str
    created_at: str
    status: Status = "open"
    #: When a newer conversation about the same shipment took over from this one.
    replaced_at: str = ""
    #: Part of the console's live demo (`demo.py`), and whether a script plays its customer.
    demo: bool = False
    scripted: bool = False
    #: They were abusive once and have been offered a person. The next time they are handed over.
    upset: bool = False
    #: What a person changed in the TMS in this chat, one line each, so the agent knows of it.
    team_did: str = ""
    #: The TMS has no language for them, so the chat's follows what they write, until they ask for
    #: one by name.
    follows: bool = False


@dataclass(frozen=True)
class Message:
    seq: int
    sender: Sender
    text: str
    at: str


class ConversationStore:
    """`store` is a LangGraph store; `secret` keys the phone hash and must not change."""

    def __init__(
        self,
        store: Any,
        *,
        secret: bytes,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        if not secret:
            raise ValueError("a secret is needed to hash phone numbers")
        self._store = store
        self._secret = secret
        self._clock = clock
        self._locks: dict[str, asyncio.Lock] = {}
        self._changes: Counter[str] = Counter()

    def version(self, conversation_id: str) -> tuple[int, int]:
        """Changes with the conversation, its messages, or who has opted out."""
        return self._changes[conversation_id], self._changes[""]

    async def delete(self, conversation: Conversation) -> None:
        """The conversation and what was said in it. An opt-out is kept."""
        async with self._lock(conversation.id):
            await self._store.adelete(CONVERSATIONS, conversation.id)
            for message in await self.messages(conversation.id):
                await self._store.adelete((*MESSAGES, conversation.id), f"{message.seq:06d}")
            current = await self._store.aget(CURRENT, conversation.awb)
            if current and current.value["id"] == conversation.id:
                await self._store.adelete(CURRENT, conversation.awb)
                key = current.value["ndr_id"]
                first = await self._store.aget(STARTED, key) if key else None
                if first and first.value["id"] == conversation.id:
                    await self._store.adelete(STARTED, key)
            del self._changes[conversation.id]

    async def start(
        self,
        *,
        awb: str,
        phone: str,
        brand: str = "",
        reason_code: str = "",
        language: str = "",
        key: str | None = None,
        ndr_id: str = "",
        demo: bool = False,
        follows: bool = False,
    ) -> Conversation:
        """A new conversation. With `key`, a second call returns the first one's, so the feed can
        safely repeat itself."""
        async with self._lock(f"start:{key}"):
            if key is not None and (first := await self.started(key)) is not None:
                return first
            conversation = Conversation(
                id=f"c-{uuid.uuid4().hex}",
                awb=awb,
                brand=brand,
                reason_code=reason_code,
                customer=self._customer(phone),
                language=language,
                created_at=self._clock().isoformat(),
                demo=demo,
                follows=follows,
            )
            await self._put(conversation)
            await self._store.aput(CURRENT, awb, {"id": conversation.id, "ndr_id": ndr_id})
            if key is not None:
                await self._store.aput(STARTED, key, {"id": conversation.id})
            return conversation

    async def started(self, key: str) -> Conversation | None:
        item = await self._store.aget(STARTED, key)
        return await self.get(item.value["id"]) if item else None

    async def current(self, awb: str) -> tuple[Conversation, str] | None:
        """The shipment's latest conversation, with the id of the NDR it is about."""
        item = await self._store.aget(CURRENT, awb)
        return (await self.get(item.value["id"]), item.value["ndr_id"]) if item else None

    async def get(self, conversation_id: str) -> Conversation:
        item = await self._store.aget(CONVERSATIONS, conversation_id)
        if item is None:
            raise KeyError(conversation_id)
        return Conversation(**item.value)

    async def all(self) -> list[Conversation]:
        """Every conversation, oldest first."""
        values = await self._search(CONVERSATIONS)
        return sorted((Conversation(**v) for v in values), key=lambda c: (c.created_at, c.id))

    async def update(
        self,
        conversation_id: str,
        *,
        status: Status | None = None,
        language: str | None = None,
        replaced_at: str | None = None,
        scripted: bool | None = None,
        upset: bool | None = None,
        team_did: str | None = None,
        follows: bool | None = None,
    ) -> Conversation:
        async with self._lock(conversation_id):
            conversation = await self.get(conversation_id)
            changes = {
                "status": status,
                "language": language,
                "replaced_at": replaced_at,
                "scripted": scripted,
                "upset": upset,
                "team_did": team_did,
                "follows": follows,
            }
            conversation = replace(
                conversation, **{k: v for k, v in changes.items() if v is not None}
            )
            await self._put(conversation)
            return conversation

    async def add(self, conversation_id: str, sender: Sender, text: str) -> Message:
        """Record a message. This does not check opt-out: sending goes through the `Channel`."""
        async with self._lock(conversation_id):
            await self.get(conversation_id)
            seq = len(await self.messages(conversation_id)) + 1
            message = Message(seq, sender, text, self._clock().isoformat())
            await self._store.aput((*MESSAGES, conversation_id), f"{seq:06d}", asdict(message))
            self._changes[conversation_id] += 1
            return message

    async def messages(self, conversation_id: str, *, after: int = 0) -> list[Message]:
        """In order; `after` is the last `seq` the caller already has."""
        values = await self._search((*MESSAGES, conversation_id))
        return sorted((Message(**v) for v in values if v["seq"] > after), key=lambda m: m.seq)

    async def opt_out(self, conversation_id: str) -> None:
        """The customer said STOP: no further message from any of their conversations."""
        conversation = await self.get(conversation_id)
        await self._store.aput(OPTED_OUT, conversation.customer, {"at": self._clock().isoformat()})
        self._changes[""] += 1

    async def is_opted_out(self, conversation_id: str) -> bool:
        conversation = await self.get(conversation_id)
        return await self._store.aget(OPTED_OUT, conversation.customer) is not None

    def _customer(self, phone: str) -> str:
        digits = re.sub(r"\D", "", phone)[-10:]  # "+91 98…" and "98…" are one person
        if len(digits) < 10:
            raise ValueError("a phone number needs ten digits")
        return hmac.new(self._secret, digits.encode(), hashlib.sha256).hexdigest()

    def _lock(self, name: str) -> asyncio.Lock:
        return self._locks.setdefault(name, asyncio.Lock())

    async def _put(self, conversation: Conversation) -> None:
        await self._store.aput(CONVERSATIONS, conversation.id, asdict(conversation))
        self._changes[conversation.id] += 1

    async def _search(self, namespace: tuple[str, ...]) -> list[dict[str, Any]]:
        values: list[dict[str, Any]] = []
        while page := await self._store.asearch(namespace, limit=_PAGE, offset=len(values)):
            values.extend(item.value for item in page)
        return values
