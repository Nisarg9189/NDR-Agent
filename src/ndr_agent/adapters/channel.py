"""The one way a message reaches a customer."""

from __future__ import annotations

from typing import Protocol

from ndr_agent.adapters.conversations import ConversationStore, Sender


class Channel(Protocol):
    async def send(self, conversation_id: str, text: str, *, sender: Sender = "agent") -> bool:
        """False when the message must not go out: nothing was sent, so do not retry."""
        ...


class StoreChannel:
    """The web chat and the test routes: a message is sent once it is in the conversation, where
    both of them read it.

    Nothing goes to a customer who opted out, so say goodbye before recording the opt-out. The
    agent is also silent once ops took over or the conversation closed.
    """

    def __init__(self, conversations: ConversationStore) -> None:
        self._conversations = conversations

    async def send(self, conversation_id: str, text: str, *, sender: Sender = "agent") -> bool:
        if await self._conversations.is_opted_out(conversation_id):
            return False
        if sender == "agent":
            if (await self._conversations.get(conversation_id)).status != "open":
                return False
        await self._conversations.add(conversation_id, sender, text)
        return True
