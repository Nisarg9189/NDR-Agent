"""Addresses and pincodes reach the LLM as placeholders, and are put back in what it answers.

Each request is masked; the saved history keeps the real text. The model copies a placeholder into a
tool call or a reply, and the real value is restored there, so tools write the customer's address
and the customer reads it back, while the provider's logs hold neither.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage

from ndr_agent.redact import Span

NOTE = (
    "Addresses and pincodes are hidden from you as [ADDRESS_1], [PINCODE_1] and so on. Each stands "
    "for the customer's real text: copy it exactly into tools and replies, and treat it as given. "
    "Never ask for a value again because it is hidden, and never invent one. A city stays visible."
)
_PLACEHOLDER = re.compile(r"\[?\b(ADDRESS|PINCODE)_(\d+)\b\]?")


class _Vault:
    """One request's placeholders. The same text gets the same one."""

    def __init__(self, find: Callable[[str], list[Span]]) -> None:
        self._find = find
        self._tokens: dict[tuple[str, str], str] = {}
        self._values: dict[str, str] = {}

    def learn(self, value: object) -> None:
        """Note what is private in `value`, numbered in reading order. Do this for the whole request
        before hiding: the model may find an address in one sentence and miss it in another."""
        if isinstance(value, str):
            for start, end, kind in self._find(value):
                self._token(kind, value[start:end])
        elif isinstance(value, dict):
            self.learn(list(value.values()))
        elif isinstance(value, list):
            for item in value:
                self.learn(item)

    def hide(self, value: object) -> object:
        if isinstance(value, str):
            # Longest first, so a whole address is taken before a part of it.
            for (_kind, text), token in sorted(self._tokens.items(), key=lambda t: -len(t[0][1])):
                value = value.replace(text, token)
            return value
        if isinstance(value, dict):
            return {k: self.hide(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.hide(v) for v in value]
        return value

    def restore(self, value: object) -> object:
        """An unknown placeholder becomes empty, so no tool writes "[ADDRESS_9]" to the TMS."""
        if isinstance(value, str):
            return _PLACEHOLDER.sub(lambda m: self._values.get(f"{m[1]}_{m[2]}", ""), value)
        if isinstance(value, dict):
            return {k: self.restore(v) for k, v in value.items()}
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

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        vault = _Vault(self._find)
        for message in request.messages:
            vault.learn(message.content)
            if isinstance(message, AIMessage):
                vault.learn([call["args"] for call in message.tool_calls])
        messages = [_changed(m, vault.hide) for m in request.messages]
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
