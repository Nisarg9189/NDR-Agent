"""No message to a customer may promise a refund, a discount or free delivery.

The check is deliberately blunt: any mention of money back, a price cut or free delivery is replaced
with a fixed, safe answer, even when the model was refusing. It covers English, romanised Hindi,
Devanagari and Tamil by keyword, so a paraphrase can slip past: it backs up the prompt.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Callable, Mapping

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, ToolMessage

from ndr_agent.changes import RETURNED
from ndr_agent.messages import GOODBYE, TOO_LONG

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
    r"\b(?:hai|hain|nahi|aap|aap(?:ko|ka|ke|ki|se)|hamari|humari|mein|liye|kar|milega|milegi|sakte|sakta|hum)\b",
    re.IGNORECASE,
)

_REFUSAL = {
    "hinglish": "Main paise wapas karne ya daam badalne ka vaada nahi kar sakta.",
    "en": "I can't offer money back or change the price.",
    "hi": "मैं कीमत बदलने या पैसे लौटाने का वादा नहीं कर सकता।",
    "ta": "விலையை மாற்றவோ பணம் தருவதாகவோ என்னால் உறுதியளிக்க முடியாது.",
}
_OFFER = {
    "hinglish": "Main nayi delivery book kar sakta hoon ya parcel wapas bhej sakta hoon.",
    "en": "I can book a new delivery or arrange a return.",
    "hi": "मैं नई डिलीवरी तय कर सकता हूँ या पार्सल वापस भेज सकता हूँ।",
    "ta": "புதிய டெலிவரியை பதிவு செய்யலாம் அல்லது பார்சலைத் திருப்பி அனுப்பலாம்.",
}
SAFE_REPLIES = {code: f"{no} {_OFFER[code]}" for code, no in _REFUSAL.items()}
#: Once the parcel is going back, there is no delivery or return left to offer.
_RETURNING = {
    "hinglish": "Aapka parcel seller ke paas wapas ja raha hai.",
    "en": "Your parcel is going back to the seller.",
    "hi": "आपका पार्सल विक्रेता के पास वापस जा रहा है।",
    "ta": "உங்கள் பார்சல் விற்பனையாளருக்குத் திரும்பிச் செல்கிறது.",
}
AFTER_RETURN = {code: f"{no} {_RETURNING[code]}" for code, no in _REFUSAL.items()}
#: The lines a tool sends for the model, by the argument that holds them.
_TOOL_LINES = {"goodbye": GOODBYE, "message": TOO_LONG}


def promises(text: str) -> bool:
    return bool(_PROMISE.search(text))


def safe_reply(text: str, replies: Mapping[str, str] = SAFE_REPLIES) -> str:
    """The fixed answer in the language `text` looks to be in."""
    if re.search(r"[\u0900-\u097f]", text):
        return replies["hi"]
    if re.search(r"[\u0b80-\u0bff]", text):
        return replies["ta"]
    return replies["hinglish" if _HINGLISH.search(text) else "en"]


def _is_returned(request: ModelRequest) -> bool:
    """Whether a return was saved, by our team (in the prompt) or by the agent (a tool's answer)."""
    prompt = request.system_message.text if request.system_message else ""
    return RETURNED in prompt or any(
        isinstance(m, ToolMessage) and m.text == f"DONE: {RETURNED}" for m in request.messages
    )


def _checked(message: AIMessage, replies: Mapping[str, str]) -> AIMessage:
    changes: dict = {}
    # Every text the customer can receive: the reply, and the lines a tool sends for the model.
    if message.text and promises(message.text):
        changes["content"] = safe_reply(message.text, replies)
    calls = []
    for call in message.tool_calls:
        for name, lines in _TOOL_LINES.items():
            text = str(call["args"].get(name, ""))
            if promises(text):
                call = {**call, "args": {**call["args"], name: safe_reply(text, lines)}}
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
        replies = AFTER_RETURN if _is_returned(request) else SAFE_REPLIES
        return ModelResponse(
            result=[
                _checked(m, replies) if isinstance(m, AIMessage) else m for m in response.result
            ],
            structured_response=response.structured_response,
        )
