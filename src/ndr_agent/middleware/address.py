"""Addresses, pincodes and names reach the LLM as placeholders, and are put back in what it answers.

Each request is masked; the saved history keeps the real text. The model copies a placeholder into a
tool call or a reply, and the real value is restored there, so tools write the customer's address
and the customer reads it back, while the provider's logs hold neither.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from ndr_agent.harness.privacy import OPAQUE
from ndr_agent.middleware.today import is_ours
from ndr_agent.redact import Span

NOTE = (
    "Addresses, pincodes and names are hidden from you as [ADDRESS_1], [PINCODE_1], [NAME_1] and so on. Each stands "
    "for the customer's real text ([LANDMARK_1] goes in the landmark field): copy it exactly into tools and replies, and treat it as given. "
    "Never ask for a value again because it is hidden, and never invent one. A city stays visible. "
    'After "Address change: [ADDRESS_1]" you have the house, street and area: only the pincode is '
    "missing."
)
_PLACEHOLDER = re.compile(r"\[?\b(ADDRESS|LANDMARK|PINCODE|NAME)_(\d+)\b\]?")


_SHORTEST = 3
_MARKS = " \t\n*_`\"'?!,;:"


def _whole(text: str) -> str:
    """A pattern for `text` that does not match inside a longer word or number."""
    start = r"(?<!\w)" if text[0].isalnum() else ""
    end = r"(?!\w)" if text[-1].isalnum() else ""
    return f"{start}{re.escape(text)}{end}"


class _Vault:
    """One request's placeholders. The same text gets the same one."""

    def __init__(self, find: Callable[[str], list[Span]]) -> None:
        self._find = find
        self._tokens: dict[tuple[str, str], str] = {}
        self._values: dict[str, str] = {}

    def learn(self, value: object, find: Callable[[str], list[Span]] | None = None) -> None:
        """Note what is private in `value`, numbered in reading order. Do this for the whole request
        before hiding: the model may find an address in one sentence and miss it in another."""
        find = find or self._find
        if isinstance(value, str):
            for start, end, kind in find(value):
                # Our own reply may say "**Flat 2, MG Road**?": the marks are not the address, and
                # would be saved with it.
                text = value[start:end].strip(_MARKS)
                # A character or two ("1") identifies nobody, and hiding it would break other text.
                if len(text) >= _SHORTEST:
                    self._token(kind, text)
        elif isinstance(value, dict):
            self.learn([v for k, v in value.items() if k not in OPAQUE], find)
        elif isinstance(value, list):
            for item in value:
                self.learn(item, find)

    def hide(self, value: object) -> object:
        if isinstance(value, str):
            tokens = {text: token for (_kind, text), token in self._tokens.items()}
            if not tokens:
                return value
            # Longest first, so a whole address is taken before a part of it. One pass, so that
            # nothing is replaced inside a placeholder just written.
            found = "|".join(_whole(text) for text in sorted(tokens, key=len, reverse=True))
            return re.sub(found, lambda m: tokens[m[0]], value)
        if isinstance(value, dict):
            return {k: v if k in OPAQUE else self.hide(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.hide(v) for v in value]
        return value

    def restore(self, value: object) -> object:
        """An unknown placeholder becomes empty, so no tool writes "[ADDRESS_9]" to the TMS."""
        if isinstance(value, str):
            return _PLACEHOLDER.sub(lambda m: self._values.get(f"{m[1]}_{m[2]}", ""), value)
        if isinstance(value, dict):
            return {k: v if k in OPAQUE else self.restore(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.restore(v) for v in value]
        return value

    def _token(self, kind: str, text: str) -> str:
        if (kind, text) not in self._tokens:
            name = f"{kind}_{len(self._values) + 1}"
            self._tokens[kind, text] = f"[{name}]"
            self._values[name] = text
        return self._tokens[kind, text]


def _changed(message: BaseMessage, apply: Callable[[object], object]) -> BaseMessage:
    changes: dict = {"content": apply(message.content)}
    if isinstance(message, AIMessage):
        changes["tool_calls"] = [
            {**call, "args": apply(call["args"])} for call in message.tool_calls
        ]
    return message.model_copy(update=changes)


class AddressMaskMiddleware(AgentMiddleware):
    def __init__(self, find: Callable[[str], list[Span]]) -> None:
        super().__init__()
        self._find = find
        # A slow finder offers a fast one for what the customer did not type.
        self._quick = getattr(find, "quick", find)

    def _learn(self, vault: _Vault, messages: list) -> None:
        for message in messages:
            # Its dates were once taken for an address, and the model sent the note to a customer.
            if is_ours(message):
                continue
            find = self._find if isinstance(message, HumanMessage) else self._quick
            vault.learn(message.content, find)
            if isinstance(message, AIMessage):
                vault.learn([call["args"] for call in message.tool_calls], find)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        vault = _Vault(self._find)
        # Off the event loop: a search can take a second, and other customers are waiting.
        await asyncio.to_thread(self._learn, vault, request.messages)
        messages = [m if is_ours(m) else _changed(m, vault.hide) for m in request.messages]
        prompt = request.system_message.text if request.system_message else ""
        response = await handler(
            request.override(
                messages=messages, system_message=SystemMessage(f"{prompt}\n\n{NOTE}".strip())
            )
        )
        result = [
            _changed(m, vault.restore) if isinstance(m, AIMessage) else m for m in response.result
        ]
        return ModelResponse(result=result, structured_response=response.structured_response)
