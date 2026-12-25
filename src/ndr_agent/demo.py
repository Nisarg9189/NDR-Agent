"""The console's live demo: every failed delivery of the sandbox, on demand.

`poll` messages each one that has no chat yet and keeps looking for new ones. `play` has scripted
customers answer some of them, so the TMS changes while someone watches. `reset` deletes the demo's
chats. What was changed in the TMS stays changed, and whoever said STOP stays opted out.

Demo chats are marked, get no reminders, teach the agent nothing and are left out of the results.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from ndr_agent.adapters.conversations import Conversation
from ndr_agent.adapters.tms import TmsClient, TmsError

if TYPE_CHECKING:
    from ndr_agent.runtime import Runtime

_LOGGER = logging.getLogger(__name__)

POLL_SECONDS = 300.0
#: Polling ends by itself: each poll takes about 40 of the TMS's 30 requests a minute.
POLL_FOR_SECONDS = 1800.0
PLAY = 20
#: A scripted customer gives up after this many messages.
TURNS = 4
_AT_ONCE = 10
#: Few, so that what one turn needs fits in the requests kept free for real customers.
_CUSTOMERS_AT_ONCE = 3

#: What each scripted customer wants, by failure reason; "book" for any other.
_WANTS = {"ADDRESS_ISSUE": "address", "COD_NOT_READY": "prepaid", "CUSTOMER_REFUSED": "return"}
_SAYS = {
    "en": {
        "book": "I was not at home. Please come tomorrow evening.",
        "address": "The house number was missing. It is Flat 12, Shanti Apartments, MG Road, near "
        "State Bank. The pincode is the same.",
        "prepaid": "I do not have cash. Please switch it to online payment.",
        "return": "I do not want it any more. Please return it.",
        "yes": "Yes, correct",
    },
    "hinglish": {
        "book": "Main ghar pe nahi tha. Kal shaam ko bhej do.",
        "address": "Ghar ka number missing tha. Flat 12, Shanti Apartments, MG Road, State Bank ke "
        "paas. Pincode same hai.",
        "prepaid": "Cash nahi hai. Online payment kar do.",
        "return": "Mujhe ab nahi chahiye. Wapas bhej do.",
        "yes": "Haan sahi hai",
    },
    "hi": {
        "book": "मैं घर पर नहीं था। कल शाम को भेज दीजिए।",
        "address": "घर का नंबर नहीं था। फ्लैट 12, शांति अपार्टमेंट, एमजी रोड, स्टेट बैंक के पास। पिनकोड वही है।",
        "prepaid": "कैश नहीं है। ऑनलाइन पेमेंट कर दीजिए।",
        "return": "मुझे अब नहीं चाहिए। वापस भेज दीजिए।",
        "yes": "हाँ, सही है",
    },
    "ta": {
        "book": "நான் வீட்டில் இல்லை. நாளை மாலை அனுப்புங்கள்.",
        "address": "வீட்டு எண் விடுபட்டிருந்தது. பிளாட் 12, சாந்தி அபார்ட்மெண்ட்ஸ், எம்ஜி ரோடு, ஸ்டேட் பேங்க் "
        "அருகில். பின்கோடு அதேதான்.",
        "prepaid": "பணம் இல்லை. ஆன்லைன் பேமெண்ட்டுக்கு மாற்றுங்கள்.",
        "return": "எனக்கு இனி வேண்டாம். திருப்பி அனுப்புங்கள்.",
        "yes": "ஆம், சரி",
    },
}


class DemoStatus(BaseModel):
    #: False without a TMS key of our own.
    available: bool = False
    polling: bool = False
    #: Reading the TMS right now, rather than waiting for the next poll.
    loading: bool = False
    #: In the latest poll: failed deliveries read, chats started, and those that had one already.
    found: int = 0
    started: int = 0
    already: int = 0
    failed: int = 0
    next_poll_at: float | None = None
    playing: bool = False
    played: int = 0
    to_play: int = 0
    resetting: bool = False
    problem: str = ""


class Demo:
    """One per process, so two people pressing the same button share one run."""

    def __init__(self, runtime: Runtime, api_key: str) -> None:
        self._runtime = runtime
        self._key = api_key
        self.status = DemoStatus(available=bool(api_key))
        self._polling: asyncio.Task[None] | None = None
        self._playing: asyncio.Task[None] | None = None
        self._resetting: asyncio.Task[None] | None = None
        #: Set by a reset, for scripted customers still waiting for their turn.
        self._leave = asyncio.Event()

    # -- polling ------------------------------------------------------------------------------

    def poll(self) -> None:
        if self.status.polling or self.status.resetting:
            return
        self._set(polling=True, problem="")
        self._polling = asyncio.create_task(self._poll())

    async def stop(self) -> None:
        await _end(self._polling)
        self._set(polling=False, loading=False, next_poll_at=None)

    async def _poll(self) -> None:
        until = time.time() + POLL_FOR_SECONDS
        try:
            while True:
                self._set(loading=True, found=0, started=0, already=0, failed=0, next_poll_at=None)
                try:
                    await self._poll_once()
                    self._set(problem="")
                except TmsError:
                    self._set(problem="The TMS did not answer. Trying again at the next check.")
                if (next_at := time.time() + POLL_SECONDS) > until:
                    return
                self._set(loading=False, next_poll_at=next_at)
                await asyncio.sleep(POLL_SECONDS)
        except Exception as error:  # noqa: BLE001 - shown in the console
            _LOGGER.warning("[demo] polling stopped: %s", type(error).__name__)
            self._set(problem="Polling stopped because of an error.")
        finally:
            self._set(polling=False, loading=False, next_poll_at=None)

    async def _poll_once(self) -> None:
        gate = asyncio.Semaphore(_AT_ONCE)

        async def one(ndr: Mapping[str, Any]) -> None:
            async with gate:
                try:
                    new = await self._runtime.start_if_new(self._key, ndr, demo=True)
                except Exception as error:  # noqa: BLE001 - one bad order must not stop the rest
                    _LOGGER.warning("[demo] not started: %s", type(error).__name__)
                    self.status.failed += 1
                    return
            if new:
                self.status.started += 1
            else:
                self.status.already += 1

        _rescue, tms = self._runtime.rescue_for(self._key)
        async for page in tms.ndr_pages():
            self.status.found += len(page)
            await asyncio.gather(*(one(ndr) for ndr in page))

    # -- scripted customers -------------------------------------------------------------------

    def play(self) -> None:
        if self.status.playing or self.status.resetting:
            return
        self._set(playing=True, played=0, to_play=0, problem="")
        self._playing = asyncio.create_task(self._play())

    async def _play(self) -> None:
        try:
            chosen = await self._choose()
            if not chosen:
                self._set(problem="No unanswered demo chats. Start polling first.")
                return
            self._set(to_play=len(chosen))
            self._runtime.wake_masker()
            gate = asyncio.Semaphore(_CUSTOMERS_AT_ONCE)

            async def one(chat: Conversation) -> None:
                async with gate:
                    if self._leave.is_set():
                        return
                    try:
                        await self._customer(chat)
                    except Exception as error:  # noqa: BLE001 - the others go on
                        _LOGGER.warning("[demo] customer failed: %s", type(error).__name__)
                self.status.played += 1

            await asyncio.gather(*(one(chat) for chat in chosen))
        finally:
            self._set(playing=False)

    async def _choose(self) -> list[Conversation]:
        """Unanswered demo chats, taking turns over reason and language so that each is seen."""
        store = self._runtime.conversations
        groups: dict[tuple[str, str], list[Conversation]] = {}
        for chat in await store.all():
            if chat.demo and not chat.scripted and chat.status == "open":
                groups.setdefault((chat.reason_code, chat.language), []).append(chat)
        chosen: list[Conversation] = []
        while groups and len(chosen) < PLAY:
            for group in list(groups):
                chat = groups[group].pop()
                if not groups[group]:
                    del groups[group]
                said = await store.messages(chat.id)
                if len(said) == 1 and said[0].sender == "agent":
                    chosen.append(chat)
                if len(chosen) == PLAY:
                    break
        return chosen

    async def _customer(self, chat: Conversation) -> None:
        store = self._runtime.conversations
        await store.update(chat.id, scripted=True)
        says = _SAYS.get(chat.language, _SAYS["en"])
        text = says[_WANTS.get(chat.reason_code, "book")]
        _rescue, tms = self._runtime.rescue_for(self._key)
        for _ in range(TURNS):
            await self._turn(tms)
            if self._leave.is_set():
                return
            await self._runtime.reply(chat.id, text)
            events = await self._runtime.timeline.read(chat.awb)
            saved = any(e.label.startswith("tms.") and e.text.startswith("DONE") for e in events)
            over = (await store.get(chat.id)).status != "open"
            if saved or over:
                return
            text = says["yes"]

    async def _turn(self, tms: TmsClient) -> None:
        """Wait until real customers have room, or a reset."""
        waits = [asyncio.create_task(tms.quiet()), asyncio.create_task(self._leave.wait())]
        await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
        for wait in waits:
            await _end(wait)

    # -- reset --------------------------------------------------------------------------------

    def reset(self) -> None:
        if self.status.resetting:
            return
        self._set(resetting=True)
        self._leave.set()
        self._resetting = asyncio.create_task(self._reset())

    async def _reset(self) -> None:
        try:
            await self.stop()
            if self._playing:
                # Not cancelled: a change being written to the TMS is finished first.
                await asyncio.gather(self._playing, return_exceptions=True)
            chats = [c for c in await self._runtime.conversations.all() if c.demo]
            gate = asyncio.Semaphore(_AT_ONCE)

            async def one(chat: Conversation) -> None:
                async with gate:
                    await self._runtime.forget_demo(chat)

            await asyncio.gather(*(one(chat) for chat in chats))
            self.status = DemoStatus(available=bool(self._key), resetting=True)
        except Exception as error:  # noqa: BLE001 - shown in the console
            _LOGGER.warning("[demo] reset failed: %s", type(error).__name__)
            self._set(problem="The reset did not finish. Try it again.")
        finally:
            self._leave.clear()
            self._set(resetting=False)

    async def aclose(self) -> None:
        for task in (self._polling, self._playing, self._resetting):
            await _end(task)

    def _set(self, **changes: Any) -> None:
        self.status = self.status.model_copy(update=changes)


async def _end(task: asyncio.Task[Any] | None) -> None:
    if task and not task.done():
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
