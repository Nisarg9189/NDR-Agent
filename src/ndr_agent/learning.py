"""Learning from finished conversations, outside the customer's turn.

design-agent's loop (`harness.learning`: notes with evidence, counted, rated, dropped when they
mislead, no person approving them), except that code drives it instead of the lead's tools, so a
customer never waits for it:

- the notes for the failure reason are in the lead's prompt;
- once the reply is sent and an action is done, one background call reviews the conversation, rates
  the notes and proposes new ones.

The review is written from the actions taken and our own replies, never the customer's words, since
a note reaches later prompts.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable, Sequence
from typing import Any

from ndr_agent.harness.learning import ObservationStore, json_in, parse_proposals
from ndr_agent.helpers import LocalHelpers

_LOGGER = logging.getLogger(__name__)

REVIEWED = ("ndr", "reviewed")
#: Tools whose DONE is an outcome worth reviewing.
OUTCOMES = frozenset(
    {
        "reschedule",
        "update_address",
        "add_landmark",
        "switch_to_prepaid",
        "confirm_return",
        "hand_to_ops",
    }
)
_ADDRESS = frozenset({"update_address", "add_landmark"})
NOTES_IN_PROMPT = 10

PROMPT = """
## What earlier conversations showed

Hints only: the rules above and the customer's wishes come first. Never mention them.

{notes}
"""

REVIEW = """\
You review one finished failed-delivery conversation, to help the next conversation with the same
failure reason rescue the parcel in fewer messages. You change nothing.

THE CONVERSATION
{job}

NOTES ALREADY SAVED
{existing}

A useful note is about a choice the next conversation can make differently:
- what to offer first, and what the customer then chose;
- what to ask first, or what could be asked in one message rather than two;
- an offer the customer turned down, and what they took instead.
Good: "Asked for day and slot in one message; the customer confirmed on the next reply."
Good: "Offered a new day, the customer chose to pay online and accept delivery."

Do not write about:
- the language, tone or greeting: these are already handled;
- the fact that an action was done, confirmed or recorded;
- any date, amount, name, address or phone number;
- refunds or discounts, or what must "always" or "never" happen.

Most conversations are routine and teach nothing: then give no observations. Never more than {limit}.
If a saved note already says it, rate that note and do not write it again.

Answer with this JSON and nothing else:
{{"observations": [{{"text": "<the note>", "evidence": ["<what in the conversation shows it>"]}}],
  "ratings": [{{"id": "o-...", "helpful": true}}]}}
With nothing to teach, "observations" is []. Rate only saved notes this conversation bears out (true) or goes against (false).
"""

#: A note with any of these is dropped, whatever the review was told.
_BANNED = re.compile(
    r"\d|https?:|refund|discount|cashback|waive|\balways\b|\bnever\b", re.IGNORECASE
)
#: Shorter than this is the answer format copied back ("..."), not a note.
MIN_WORDS = 4
#: What one review may add.
MAX_NOTES = 2


class Learning:
    """One per process. `clean` takes private details out of a line before it is kept."""

    def __init__(
        self,
        store: Any,
        helpers: LocalHelpers,
        *,
        clean: Callable[[str], str],
        addresses_hidden: bool = False,
    ) -> None:
        self._store = store
        self._notes = ObservationStore(store)
        self._helpers = helpers
        self._clean = clean
        self._addresses_hidden = addresses_hidden
        self._tasks: set[asyncio.Task[None]] = set()

    async def prompt(self, reason: str) -> str:
        """The section for the lead's system prompt; empty when there are no notes."""
        notes = await self._notes.render(_skill(reason), NOTES_IN_PROMPT)
        return PROMPT.format(notes=notes) if notes else ""

    def review(
        self,
        conversation_id: str,
        reason: str,
        actions: Sequence[str],
        replies: Sequence[str],
        customer_turns: int,
    ) -> None:
        """Review a conversation in the background and return at once. Once per conversation."""
        task = asyncio.get_running_loop().create_task(
            self._review(conversation_id, reason, list(actions), list(replies), customer_turns)
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def drain(self) -> None:
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)
            await asyncio.sleep(0)  # as in `EventBus.drain`

    async def _review(
        self,
        conversation_id: str,
        reason: str,
        actions: list[str],
        replies: list[str],
        customer_turns: int,
    ) -> None:
        try:
            if await self._store.aget(REVIEWED, conversation_id):
                return
            await self._store.aput(REVIEWED, conversation_id, {"actions": actions})
            skill = _skill(reason)
            job = (
                f"A failed delivery ({skill}). The customer sent {customer_turns} message(s). "
                f"Done: {', '.join(actions)}."
            )
            # Our replies may read an address back, which only the redactor can take out.
            private = skill == "address_issue" or _ADDRESS.intersection(actions)
            if self._addresses_hidden or not private:
                # The first message is our fixed opening: nothing to learn from it.
                job += "\nWhat we said after the opening, in order:\n"
                job += "\n".join(f"- {r}" for r in replies[1:])
            existing = await self._notes.render(skill)
            brief = REVIEW.format(
                job=self._clean(job), existing=existing or "None yet.", limit=MAX_NOTES
            )
            result = await self._helpers.for_thread(conversation_id).run(brief, effort="low")
            if result.ok:
                await self._apply(skill, result.report)
        except Exception as error:  # noqa: BLE001 - a lost review costs nothing but itself
            _LOGGER.warning("[learning] review failed: %s", type(error).__name__)

    async def _apply(self, skill: str, report: str) -> None:
        """Ratings first, so a note this review proposes again is not rated twice over."""
        value = json_in(report)
        ratings = value.get("ratings") if isinstance(value, dict) else None
        for rating in ratings if isinstance(ratings, list) else []:
            if isinstance(rating, dict) and isinstance(rating.get("helpful"), bool):
                await self._notes.vote(skill, str(rating.get("id")), rating["helpful"])
        usable = [
            p
            for p in parse_proposals(report)
            if len(p["text"].split()) >= MIN_WORDS and not _BANNED.search(p["text"])
        ]
        for proposal in usable[:MAX_NOTES]:
            await self._notes.add(
                skill,
                self._clean(proposal["text"]),
                [self._clean(item) for item in proposal["evidence"]],
            )
        await self._notes.prune(skill)


def _skill(reason: str) -> str:
    return reason.lower() or "unknown"
