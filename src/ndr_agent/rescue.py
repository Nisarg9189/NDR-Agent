"""One shipment's rescue: the first message, each customer turn, the reminder and the hand-over.

The conversation store is what was said. The lead's own history, with its tool calls and their
results, is kept by the checkpointer under the conversation's id. Each turn it is given only what it
has not seen, which includes the messages our code sent: the opening, reminders and ops.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from ndr_agent import messages
from ndr_agent.adapters.channel import Channel
from ndr_agent.adapters.conversations import Conversation, ConversationStore, Sender
from ndr_agent.adapters.tms import LIVE_RESERVE, TmsClient, TmsError
from ndr_agent.brands import BrandRules, Brands
from ndr_agent.changes import FINISHED, NOT_CONFIRMED, RETURNED, ShipmentChanges, TeamChange
from ndr_agent.harness import events as ev
from ndr_agent.harness.protocols import Waker, WakeTarget
from ndr_agent.later import OPT_OUT, SAVE, LaterSaves, Plan, Unsaved
from ndr_agent.lead import build_lead
from ndr_agent.learning import OUTCOMES, Learning
from ndr_agent.redact import Span
from ndr_agent.stop import is_stop
from ndr_agent.tools.tms_tools import build_tms_tools

_LOGGER = logging.getLogger(__name__)

PENDING = ("ndr", "pending_reminder")
#: Conversations that had their one reminder.
REMINDED = ("ndr", "reminded")
#: The last message `seq` that is already in the lead's history.
SEEN = ("ndr", "seen")
#: A customer message's own id, once it is answered.
RECEIVED = ("ndr", "received")
REMIND, HAND_OVER = "remind", "hand_over"
#: Silence before the one reminder, and after it before ops takes over. It counts from our first
#: message and again from each customer message, until the delivery is settled.
REMINDER_AFTER = timedelta(hours=1)
#: How long the order's details are used before they are read again.
DETAILS_FOR = timedelta(minutes=30)
#: Customer messages the agent answers in one conversation, so no one can run up model costs.
MESSAGE_LIMIT = 30

TEAM_DID = """
## Done by our team in this chat

This is saved in the TMS, also if a tool said NOT CONFIRMED before; the last line of a kind counts.
Do not do it again, and tell the customer it is done if they ask. Our team is finished and you have
the chat: do not say that our team will confirm it or contact them, unless you call hand_to_ops now.

{did}"""
#: Without it the agent went on to offer what the first message lists.
TEAM_RETURNED = """
The parcel is going back to the seller, and that cannot be changed here. This comes before your aim
and the options in the first message: do not offer or ask about a new delivery, an address or online
payment. Whatever they ask, answer it in a sentence and say that the parcel is going back. If the
order is cash on delivery, there is nothing to pay. Call hand_to_ops only
if they ask for the parcel or a delivery after all, or about money they already paid. A price, a
date, a number from the first message or any other question is not that: answer it yourself.
"""


class Rescue:
    """One per TMS key. `store` is the LangGraph store the conversations live in."""

    def __init__(
        self,
        *,
        model: BaseChatModel,
        tms: TmsClient,
        conversations: ConversationStore,
        channel: Channel,
        store: Any,
        waker: Waker,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        bus: ev.EventBus | None = None,
        redact: Callable[[str], list[Span]] | None = None,
        learning: Learning | None = None,
        checkpointer: Any | None = None,
        note: Callable[[str, str, str], None] = lambda _awb, _action, _detail: None,
        brands: Brands | None = None,
    ) -> None:
        self._brands = brands or Brands(store)
        self._note = note
        self._redact = redact
        self._learning = learning
        self._checkpointer = checkpointer or InMemorySaver()
        self._model = model
        self._bus = bus
        self._tms = tms
        self._conversations = conversations
        self._channel = channel
        self._store = store
        self._waker = waker
        self._clock = clock
        self._changes = ShipmentChanges(tms, clock=clock, note=note)
        self._later = LaterSaves(
            store, waker, conversations, clock=clock, note=note, key=tms.key_id
        )
        self._changes.later = self._later
        self._tools = build_tms_tools(
            tms, conversations, channel, clock=clock, note=note, changes=self._changes
        )
        self._locks: dict[str, asyncio.Lock] = {}
        #: Each shipment's NDR and when it goes stale. In memory only: it holds the phone number.
        self._details: dict[str, tuple[datetime, Mapping[str, Any]]] = {}
        #: The newest message of each conversation that is still being answered.
        self._latest: dict[str, tuple[str, asyncio.Task[list[str]]]] = {}

    async def start(
        self, ndr: Mapping[str, Any], *, key: str | None = None, demo: bool = False
    ) -> tuple[Conversation, list[str]]:
        """Open a conversation for an NDR and send the first message. A shipment has one active
        conversation: a repeated start returns it, and a newer one closes it."""
        customer = ndr.get("customer") or {}
        rules = await self._brands.rules(str(ndr.get("brand") or ""))
        on_record = messages.on_record(ndr)
        language = on_record or messages.DEFAULT
        if language not in rules.languages:
            language = rules.fallback
        awb, ndr_id = str(ndr["awb"]), str(ndr.get("ndr_id") or "")
        self._remember(awb, ndr)
        async with self._lock(f"awb:{awb}"):
            conversation = await self._conversations.started(key) if key else None
            if conversation is None:
                conversation = await self._reuse_or_close(awb, ndr_id)
            if conversation is None:
                conversation = await self._conversations.start(
                    awb=awb,
                    phone=str(customer.get("phone", "")),
                    brand=str(ndr.get("brand", "")),
                    reason_code=str(ndr.get("reason_code", "")),
                    language=language,
                    key=key,
                    ndr_id=ndr_id,
                    demo=demo,
                    follows=on_record is None,
                )
        async with self._lock(conversation.id):
            if not await self._conversations.messages(conversation.id):
                remark = str(ndr.get("courier_remark") or "")
                text = messages.first(
                    conversation.language,
                    brand=conversation.brand,
                    reason_code=conversation.reason_code,
                    remark=remark,
                    options=messages.offers(
                        conversation.reason_code,
                        rules.actions,
                        cash=str(ndr.get("payment_mode") or "").upper() == "COD",
                        remark=remark,
                    ),
                    languages=rules.languages,
                )
                if await self._channel.send(conversation.id, text):
                    self._note(conversation.awb, "customer_contacted", conversation.reason_code)
                    if not demo:
                        await self._schedule(conversation.id, REMIND)
            return conversation, await self._sent_after(conversation.id, 0)

    async def _reuse_or_close(self, awb: str, ndr_id: str) -> Conversation | None:
        """The shipment's conversation if it should go on; otherwise it is closed."""
        if (current := await self._conversations.current(awb)) is None:
            return None
        old, old_ndr = current
        async with self._lock(old.id):
            old = await self._conversations.get(old.id)
            if old_ndr == ndr_id:
                said = await self._conversations.messages(old.id)
                # Nobody has answered yet, so this is the same start sent again.
                unanswered = not any(m.sender == "customer" for m in said)
                if old.status == "open" and unanswered and not old.demo:
                    return old
            elif old.status == "human":
                return old  # the delivery failed again while the team is already talking to them
            await self._cancel(old.id)
            await self._later.drop(old.id)
            if old.status != "closed":
                self._note(awb, "closed", "a newer chat replaced it")
            await self._conversations.update(
                old.id, status="closed", replaced_at=self._clock().isoformat()
            )
        return None

    async def reply(self, conversation_id: str, text: str, *, message_id: str = "") -> list[str]:
        """Take one customer message and return what was sent back, once every action is done.

        A message sent twice is answered once. `message_id`, if the sender gives one, says so at any
        time. Without it, only the same text again while the first is still being answered counts: a
        customer may well say "yes" to two questions in a row."""
        text = text.strip()
        said, task = self._latest.get(conversation_id, ("", None))
        if task is None or said != text:
            # A task of its own, so a caller that gives up does not stop a half-made change.
            task = asyncio.create_task(self._take(conversation_id, text, message_id))
            self._latest[conversation_id] = (text, task)
        try:
            return await asyncio.shield(task)
        finally:
            if task.done() and self._latest.get(conversation_id, ("", None))[1] is task:
                del self._latest[conversation_id]

    async def _take(self, conversation_id: str, text: str, message_id: str) -> list[str]:
        async with self._lock(conversation_id):
            conversation = await self._conversations.get(conversation_id)
            again = f"{conversation_id}:{message_id}"
            if message_id and (item := await self._store.aget(RECEIVED, again)) is not None:
                return await self._answers_to(conversation_id, item.value["seq"])
            received = await self._conversations.add(conversation_id, "customer", text)
            await self._cancel(conversation_id)
            if await self._conversations.is_opted_out(conversation_id):
                return []
            rules = await self._brands.rules(conversation.brand)
            # For our own messages in this turn; the model judges the language better, below.
            language = messages.written_in(text) if conversation.follows else None
            if language in rules.languages and language != conversation.language:
                conversation = await self._conversations.update(conversation_id, language=language)
            if is_stop(text):
                await self._stop(conversation)
            elif conversation.status == "open":
                await self._respond(conversation, rules)
            if message_id:
                await self._store.aput(RECEIVED, again, {"seq": received.seq})
            return await self._sent_after(conversation_id, received.seq)

    async def _respond(self, conversation: Conversation, rules: BrandRules) -> None:
        """The agent's turn, with the reminder that follows if the customer goes silent."""
        if await self._over_limit(conversation.id):
            await self._channel.send(
                conversation.id, messages.in_language(messages.TOO_LONG, conversation.language)
            )
            await self._conversations.update(conversation.id, status="human")
            self._note(conversation.awb, "handed_to_ops", "message limit")
            return
        # Set before answering, so a crash halfway does not leave the customer forgotten.
        await self._remind_later(conversation)
        settled = await self._answer(conversation, rules)
        now = await self._conversations.get(conversation.id)
        if settled or now.status != "open":
            await self._cancel(conversation.id)

    async def _remind_later(self, conversation: Conversation) -> None:
        if not conversation.demo:
            reminded = await self._store.aget(REMINDED, conversation.id) is not None
            await self._schedule(conversation.id, HAND_OVER if reminded else REMIND)

    async def _answers_to(self, conversation_id: str, seq: int) -> list[str]:
        """What we said after one customer message and before their next."""
        answers = []
        for message in await self._conversations.messages(conversation_id, after=seq):
            if message.sender == "customer":
                break
            if message.sender == "agent":
                answers.append(message.text)
        return answers

    async def _over_limit(self, conversation_id: str) -> bool:
        said = await self._conversations.messages(conversation_id)
        return sum(message.sender == "customer" for message in said) > MESSAGE_LIMIT

    async def take_over(self, conversation_id: str) -> None:
        """A person answers from here on; the agent and its reminders stop."""
        async with self._lock(conversation_id):
            conversation = await self._conversations.get(conversation_id)
            if conversation.status == "human":
                return
            await self._cancel(conversation_id)
            await self._conversations.update(conversation_id, status="human")
            self._note(conversation.awb, "handed_to_ops", "taken over in the console")

    async def change(self, conversation_id: str, change: TeamChange) -> str:
        """A person changes the shipment, once they have the chat, and the customer is told.
        The result as a tool gives it."""
        async with self._lock(conversation_id):
            conversation = await self._conversations.get(conversation_id)
            if conversation.status != "human":
                raise PermissionError(conversation_id)
            result = await self._changes.by_team(conversation.awb, change)
            self._details.pop(conversation.awb, None)  # the city or payment may have changed
            if result.startswith("DONE: "):
                did = f"{conversation.team_did}- {result.removeprefix('DONE: ')}\n"
                await self._conversations.update(conversation_id, team_did=did)
                told = messages.by_team(
                    conversation.language, change.action, date_iso=change.date, slot=change.slot
                )
                await self._channel.send(conversation_id, told, sender="ops")
            return result

    async def hand_back(self, conversation_id: str, *, settled: bool) -> bool:
        """The agent answers from here on, first of all a message nobody has answered. `settled`: a
        change is saved, so no reminder. False if the customer used up the agent's messages."""
        async with self._lock(conversation_id):
            conversation = await self._conversations.get(conversation_id)
            if conversation.status != "human":
                return True
            if await self._over_limit(conversation_id):
                return False
            conversation = await self._conversations.update(conversation_id, status="open")
            self._note(conversation.awb, "handed_to_agent", "")
            if (await self._conversations.messages(conversation_id))[-1].sender == "customer":
                await self._respond(conversation, await self._brands.rules(conversation.brand))
            elif not settled:
                await self._remind_later(conversation)
            return True

    async def close(self, conversation_id: str) -> None:
        """The team is done with it: no more agent replies or reminders."""
        async with self._lock(conversation_id):
            conversation = await self._conversations.get(conversation_id)
            if conversation.status == "closed":
                return
            await self._cancel(conversation_id)
            await self._later.drop(conversation_id)
            await self._conversations.update(conversation_id, status="closed")
            self._note(conversation.awb, "closed", "closed in the console")

    async def ops_say(self, conversation_id: str, text: str) -> bool:
        async with self._lock(conversation_id):
            return await self._channel.send(conversation_id, text, sender="ops")

    async def due(self, conversation_id: str, kind: str) -> None:
        """The waker's delivery: one reminder, then the conversation goes to ops. A shipment that
        finished meanwhile closes the conversation without a message."""
        if kind == SAVE:
            return await self._save_again(conversation_id)
        conversation = await self._conversations.get(conversation_id)
        if conversation.status != "open":
            return
        before = await self._conversations.messages(conversation_id)
        # Read before taking the lock: this may wait for the rate limit, and the customer may write.
        try:
            shipment = await self._tms.shipment(conversation.awb, reserve=LIVE_RESERVE)
        except TmsError:
            shipment = None
        async with self._lock(conversation_id):
            conversation = await self._conversations.get(conversation_id)
            if conversation.status != "open":
                return
            if len(await self._conversations.messages(conversation_id)) != len(before):
                return  # they wrote meanwhile, which set a new timer
            if shipment is None:
                # "Still waiting" may be untrue, so a person looks instead.
                await self._conversations.update(conversation_id, status="human")
                self._note(conversation.awb, "handed_to_ops", "shipment status unreadable")
                return
            status = str(shipment.get("status"))
            if status in FINISHED:
                await self._conversations.update(conversation_id, status="closed")
                self._note(conversation.awb, "closed", FINISHED[status])
                return
            if kind == REMIND:
                text = messages.reminder(conversation.language, brand=conversation.brand)
                if await self._channel.send(conversation_id, text):
                    self._note(conversation.awb, "reminder_sent", "")
                    await self._store.aput(REMINDED, conversation_id, {})
                    await self._schedule(conversation_id, HAND_OVER)
            else:
                await self._conversations.update(conversation_id, status="human")
                self._note(conversation.awb, "handed_to_ops", "no reply")

    async def _stop(self, conversation: Conversation) -> None:
        """Say goodbye once, then opt out. Our own list first: it holds if the TMS is down."""
        await self._channel.send(
            conversation.id, messages.in_language(messages.GOODBYE, conversation.language)
        )
        await self._conversations.opt_out(conversation.id)
        await self._conversations.update(conversation.id, status="closed")
        self._note(conversation.awb, "opted_out", "STOP")
        async with self._changes.lock(conversation.awb):
            await self._changes.opt_out(conversation.awb)

    async def _save_again(self, conversation_id: str) -> None:
        """The waker's delivery: try what the TMS could not save, and tell the customer."""
        conversation = await self._conversations.get(conversation_id)
        if (unsaved := await self._later.get(conversation_id)) is None:
            return
        if why := self._give_up(unsaved):
            for plan in unsaved.plans:
                await self._later.settle(conversation_id, plan)
            self._note(conversation.awb, "save_stopped", why)
            return
        # Read before taking the locks: with the TMS down this is slow, and the customer may write.
        await self._tms.quiet()
        try:
            await self._tms.shipment(conversation.awb, reserve=LIVE_RESERVE)
        except TmsError:
            await self._try_later(conversation_id)
            return
        async with self._lock(conversation_id):
            # In the order they were made. The customer may have changed their mind meanwhile.
            unsaved = await self._later.get(conversation_id)
            for plan in unsaved.plans if unsaved else ():
                if not await self._save_one(conversation_id, plan):
                    break

    def _give_up(self, unsaved: Unsaved) -> str:
        if not self._later.ours(unsaved):
            return "the app restarted without this chat's TMS key"
        return "the TMS did not save it for a day" if self._later.expired(unsaved) else ""

    async def _try_later(self, conversation_id: str) -> None:
        async with self._lock(conversation_id):
            if (unsaved := await self._later.get(conversation_id)) is not None:
                await self._later.again(conversation_id, unsaved)

    async def _save_one(self, conversation_id: str, plan: Plan) -> bool:
        """False if the TMS still cannot save, so trying the next one is no use."""
        conversation = await self._conversations.get(conversation_id)
        if conversation.status == "human" and not plan.team and plan.action != OPT_OUT:
            since = await self._conversations.messages(conversation_id, after=plan.seq)
            if any(message.sender != "agent" for message in since):
                await self._later.settle(conversation_id, plan)
                self._note(conversation.awb, "save_stopped", "a person went on with the chat")
                return True
        async with self._changes.lock(conversation.awb):
            result = await self._changes.again(conversation.awb, plan)
            if result.startswith(NOT_CONFIRMED):
                if (unsaved := await self._later.get(conversation_id)) is not None:
                    await self._later.again(conversation_id, unsaved)
                return False
            await self._later.settle(conversation_id, plan)
        if not result.startswith("DONE"):
            why = result.partition(": ")[2].partition(". ")[0].rstrip(".")
            self._note(conversation.awb, "save_stopped", why)
            return True
        self._details.pop(conversation.awb, None)  # the city or payment may have changed
        if plan.action != OPT_OUT:
            # Its own message was not enough: asked about it, the agent said it was still waiting.
            did = f"{conversation.team_did}- {result.removeprefix('DONE: ')}\n"
            await self._conversations.update(conversation_id, team_did=did)
            told = messages.by_team(
                conversation.language,
                plan.action,
                date_iso=plan.args.get("date", ""),
                slot=plan.args.get("slot", ""),
            )
            # The agent is silent once a person has the chat.
            sender: Sender = "ops" if conversation.status == "human" else "agent"
            await self._channel.send(conversation_id, told, sender=sender)
        return True

    async def _answer(self, conversation: Conversation, rules: BrandRules) -> bool:
        """Answer the customer. True if they should get no reminder: a change is saved, now or
        earlier in the chat, or may have been, or this message was an angry one."""
        try:
            ndr = await self._ndr(conversation.awb)
            notes = ""
            if self._learning:
                notes = await self._learning.prompt(conversation.reason_code)
            if conversation.team_did:
                notes += TEAM_DID.format(did=conversation.team_did)
                if RETURNED in conversation.team_did:
                    notes += TEAM_RETURNED
            lead = build_lead(
                self._model,
                self._tools,
                ndr,
                clock=self._clock,
                bus=self._bus,
                redact=self._redact,
                notes=notes,
                rules=rules,
                language=conversation.language,
                follows=conversation.follows,
                checkpointer=self._checkpointer,
            )
            config = {"configurable": {"thread_id": conversation.id}}
            new = await self._unseen(conversation.id, lead, config)
            result = await lead.ainvoke({"messages": new}, config=config)
            # What this turn added: everything after the last message we gave it.
            ids = [m.id for m in result["messages"]]
            turn = result["messages"][ids.index(new[-1].id) + 1 :]
        except Exception as error:  # noqa: BLE001 - the customer still gets an answer
            _LOGGER.warning("[rescue] turn failed: %s", type(error).__name__)
            await self._hand_over(conversation.id)
            return False
        if any(isinstance(m, ToolMessage) and m.name in OUTCOMES for m in turn):
            self._details.pop(conversation.awb, None)  # the city or payment may have changed
        for message in turn:
            # A crashed tool may have written or not, and the customer hears we will check.
            if isinstance(message, ToolMessage) and message.status == "error":
                self._note(conversation.awb, "needs_check", message.name or "")
        last = turn[-1]
        answer = last.text.strip() if isinstance(last, AIMessage) else ""
        if last.response_metadata.get("partial"):
            await self._hand_over(conversation.id)
        elif answer:
            await self._channel.send(conversation.id, answer)
            # They asked for another language and the model gave it: from here on it is the chat's.
            # With one on record, an answer that drifts without being asked changes nothing.
            asked = any(
                isinstance(m, HumanMessage) and messages.names_a_language(m.text) for m in new
            )
            # Roman letters that show no language, such as "Which day?", are English.
            language = messages.written_in(answer) or (messages.DEFAULT if asked else None)
            if (asked or conversation.follows) and language in rules.languages:
                await self._conversations.update(
                    conversation.id, language=language, follows=conversation.follows and not asked
                )
            await self._review(conversation, turn)
        else:
            await self._hand_over(conversation.id)
        # Our reply is already in the lead's history, so it is not given to it again.
        said = await self._conversations.messages(conversation.id)
        await self._store.aput(SEEN, conversation.id, {"seq": said[-1].seq})
        # An upset customer was offered a person: a reminder would only upset them more.
        upset = any(isinstance(m, ToolMessage) and m.name == "customer_upset" for m in turn)
        if upset or conversation.team_did:
            return True
        return any(
            isinstance(m, ToolMessage)
            and m.name in OUTCOMES
            and (m.status == "error" or m.text.startswith(("DONE", NOT_CONFIRMED)))
            for m in result["messages"]
        )

    async def _ndr(self, awb: str) -> Mapping[str, Any]:
        until, ndr = self._details.get(awb, (None, {}))
        if until is None or until <= self._clock():
            ndr = await self._tms.ndr(awb) or {}
            if ndr:
                self._remember(awb, ndr)
        return ndr

    def _remember(self, awb: str, ndr: Mapping[str, Any]) -> None:
        now = self._clock()
        self._details = {k: v for k, v in self._details.items() if v[0] > now}
        self._details[awb] = (now + DETAILS_FOR, ndr)

    async def _unseen(
        self, conversation_id: str, lead: Any, config: Mapping[str, Any]
    ) -> list[BaseMessage]:
        """The messages the lead has not seen; all of them when it has no history."""
        state = await lead.aget_state(config)
        seen, new = 0, []
        if state.values.get("messages"):
            item = await self._store.aget(SEEN, conversation_id)
            seen = item.value["seq"] if item else 0
        else:
            new.append(HumanMessage(messages.OPENING, id=f"{conversation_id}:0"))
        for message in await self._conversations.messages(conversation_id, after=seen):
            kind = HumanMessage if message.sender == "customer" else AIMessage
            new.append(kind(message.text, id=f"{conversation_id}:{message.seq}"))
        return new

    async def _review(self, conversation: Conversation, turn: list[Any]) -> None:
        """Start the background review if this turn got something done. It does not wait."""
        if not self._learning or conversation.demo:
            return
        done = [
            m.name
            for m in turn
            if isinstance(m, ToolMessage) and m.name in OUTCOMES and str(m.text).startswith("DONE")
        ]
        if not done:
            return
        said = await self._conversations.messages(conversation.id)
        self._learning.review(
            conversation.id,
            conversation.reason_code,
            done,
            [m.text for m in said if m.sender == "agent"],
            sum(1 for m in said if m.sender == "customer"),
        )

    async def _hand_over(self, conversation_id: str) -> None:
        conversation = await self._conversations.get(conversation_id)
        note = messages.in_language(messages.UNAVAILABLE, conversation.language)
        await self._channel.send(conversation_id, note)
        if conversation.status == "open":
            await self._conversations.update(conversation_id, status="human")
            self._note(conversation.awb, "handed_to_ops", "the agent could not finish")

    async def _sent_after(self, conversation_id: str, seq: int) -> list[str]:
        said = await self._conversations.messages(conversation_id, after=seq)
        return [m.text for m in said if m.sender == "agent"]

    async def _schedule(self, conversation_id: str, kind: str) -> None:
        schedule_id = await self._waker.schedule(
            WakeTarget(conversation_id), self._clock() + REMINDER_AFTER, kind
        )
        await self._store.aput(PENDING, conversation_id, {"id": schedule_id})

    async def _cancel(self, conversation_id: str) -> None:
        item = await self._store.aget(PENDING, conversation_id)
        if item is not None:
            await self._waker.cancel(item.value["id"])
            await self._store.adelete(PENDING, conversation_id)

    async def forget(self, conversation_id: str) -> None:
        """Drop what is kept beside the conversation, once it is deleted."""
        await self._cancel(conversation_id)
        await self._later.forget(conversation_id)
        for namespace in (SEEN, REMINDED):
            await self._store.adelete(namespace, conversation_id)

    def _lock(self, conversation_id: str) -> asyncio.Lock:
        return self._locks.setdefault(conversation_id, asyncio.Lock())
