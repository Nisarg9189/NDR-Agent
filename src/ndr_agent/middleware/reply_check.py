"""No message to a customer may promise a refund, a discount or free delivery.

The check is deliberately blunt: any mention of money back, a price cut or free delivery is replaced
with a fixed, safe answer, even when the model was refusing. It covers English, romanised Hindi,
Devanagari and Tamil by keyword, so a paraphrase can slip past: it backs up the prompt.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Callable

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage

_LOGGER = logging.getLogger(__name__)

_PROMISE = re.compile(
    r"refund|discount|cash\s?back|money\s+back|coupon|voucher|waive|compensat|\d\s*%\s*off"
    r"|free\s+(?:of\s+(?:charge|cost)|delivery|shipping)|for\s+free|no\s+(?:extra\s+)?charge"
    r"|\bmuft\b|\bchh?oot\b|pais[ae]\s+(?:wapas|vapas)"
    r"|रिफंड|छूट|मुफ़?्त|डिस्काउंट|कैशबैक|पैसे?\s*वापस"
    r"|தள்ளுபடி|இலவச|ரீஃபண்ட்|பணத்தைத்?\s*திரு|பணம்\s*திரு",
    re.IGNORECASE,
)

_HINGLISH = re.compile(
    r"\b(?:hai|hain|nahi|aap|aapko|aapka|kar|milega|milegi|sakte|sakta|hum)\b", re.IGNORECASE
)

SAFE_REPLIES = {
    "hinglish": "Main paise wapas karne ya daam badalne ka vaada nahi kar sakta. Main nayi delivery "
    "book kar sakta hoon ya parcel wapas bhej sakta hoon.",
    "en": "I can't offer money back or change the price. I can book a new delivery or arrange "
    "a return.",
    "hi": "मैं कीमत बदलने या पैसे लौटाने का वादा नहीं कर सकता। मैं नई डिलीवरी तय कर सकता हूँ या पार्सल "
    "वापस भेज सकता हूँ।",
    "ta": "விலையை மாற்றவோ பணம் தருவதாகவோ என்னால் உறுதியளிக்க முடியாது. புதிய டெலிவரியை பதிவு செய்யலாம் "
    "அல்லது பார்சலைத் திருப்பி அனுப்பலாம்.",
}


def promises(text: str) -> bool:
    return bool(_PROMISE.search(text))


def safe_reply(text: str) -> str:
    """The fixed answer in the language `text` looks to be in."""
    if re.search(r"[\u0900-\u097f]", text):
        return SAFE_REPLIES["hi"]
    if re.search(r"[\u0b80-\u0bff]", text):
        return SAFE_REPLIES["ta"]
    return SAFE_REPLIES["hinglish" if _HINGLISH.search(text) else "en"]


def _checked(message: AIMessage) -> AIMessage:
    changes: dict = {}
    # Every text the customer can receive: the reply, and the lines a tool sends for the model.
    if message.text and promises(message.text):
        changes["content"] = safe_reply(message.text)
    calls = []
    for call in message.tool_calls:
        for name in ("goodbye", "message"):
            text = str(call["args"].get(name, ""))
            if promises(text):
                call = {**call, "args": {**call["args"], name: safe_reply(text)}}
                changes["content"] = changes.get("content", "")
        calls.append(call)
    if not changes:
        return message
    _LOGGER.warning("[reply_check] replaced a message that mentioned a refund or discount")
    # A new message, not a copy: the provider's content blocks still hold the old text and calls.
    return AIMessage(
        content=changes["content"],
        tool_calls=calls,
        id=message.id,
        usage_metadata=message.usage_metadata,
        response_metadata=message.response_metadata,
    )


class ReplyCheckMiddleware(AgentMiddleware):
    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        response = await handler(request)
        return ModelResponse(
            result=[_checked(m) if isinstance(m, AIMessage) else m for m in response.result],
            structured_response=response.structured_response,
        )
