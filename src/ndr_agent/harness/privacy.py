"""Masking by pattern, for everything the harness keeps, shows or sends to a model.

What has a fixed form is found here: phone numbers, emails, UPI ids, card numbers, Aadhaar, PAN,
one-time codes, any other long number, and a number spelled out in words. None of it is needed to
fix a delivery, so it is replaced for good. Names and street addresses have no form: `redact.py` and
`llm_redact.py` look for those.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any

# `\d` also covers Devanagari and Tamil digits. The look-arounds keep AWBs, ids and amounts whole.
_START, _END = r"(?<![\w.])", r"(?!\w|\.\d)"
_GAP = r"[\s.\-–]{0,2}"

# An Indian mobile number, with or without +91 or 0.
_PHONE = re.compile(
    rf"{_START}\(?(?:(?:\+|00)?91\)?{_GAP}|0)?[6-9६-९௬-௯](?:{_GAP}\d){{8}}{_GAP}(\d){_END}"
)
_DOT = r"\s*(?:\.|[\[(]\s*dot\s*[\])]|\s+dot\s+)\s*"
_EMAIL = re.compile(
    rf"[\w+-]+(?:{_DOT}[\w+-]+)*\s*(?:@|[\[(]\s*at\s*[\])])\s*[\w-]+(?:{_DOT}[a-z]{{2,}})+\b"
    rf"|[\w.+-]+\s+at\s+(?:the\s+rate\s+)?(?:gmail|yahoo|hotmail|outlook|rediffmail|icloud)"
    rf"(?:{_DOT}[a-z]{{2,}})*\b",
    re.IGNORECASE,
)
_UPI = re.compile(r"[\w.-]{2,}\s?@\s?[a-z]{2,}\b", re.IGNORECASE)
_PAN = re.compile(r"\b[a-z]{5}[\s-]?\d{4}[\s-]?[a-z]\b", re.IGNORECASE)
_CARD = re.compile(r"(?<![\w.-])\d(?:[\s-]?\d){12,18}(?![\w-])")
_AADHAAR = re.compile(r"(?<![\w.-])\d{4}([\s-]?)\d{4}\1\d{4}(?![\w-])")
# Nine digits or more in one piece, or read out one at a time.
_LONG = re.compile(rf"{_START}(?:\d{{9,}}|\d(?:[\s-]\d){{8,}}){_END}")

# Not a bare "pin": that is mostly the pincode.
_SECRET = (
    r"(?:\b(?:otp|cvv|cvc|password|passcode|(?:upi|atm|card|debit|credit|bank)\s+pin|expiry|exp)\b"
    r"|ओटीपी|सीवीवी|पासवर्ड|ஓடிபி|சிவிவி|கடவுச்சொல்)"
)
_CODE_AFTER = re.compile(
    rf"({_SECRET}(?:\s*(?:is|no|number|code|hai|है|:|=|-|–)){{0,3}}\s*)\d(?:[\s/-]?\d){{2,7}}(?!\w)",
    re.IGNORECASE,
)
_CODE_BEFORE = re.compile(
    rf"(?<!\w)\d{{3,8}}(\s+(?:is|hai|है|mera|meri|my|the|your){{0,1}}\s*(?:my\s+|the\s+)?{_SECRET})",
    re.IGNORECASE,
)

_DIGIT_WORDS = (
    "zero|oh|one|two|three|four|five|six|seven|eight|nine|double|triple"
    "|shunya|ek|do|teen|char|chaar|paanch|panch|chhe|chhah|che|saat|aath|nau"
    "|शून्य|ज़ीरो|जीरो|एक|दो|तीन|चार|पांच|पाँच|छह|छः|छे|सात|आठ|नौ"
    "|பூஜ்யம்|பூஜ்ஜியம்|ஒன்று|ஒன்னு|இரண்டு|ரெண்டு|மூன்று|மூணு|நான்கு|நாலு|ஐந்து|அஞ்சு|ஆறு|ஏழு|எட்டு|ஒன்பது"
)
# Eight digits or more, so a spelled-out pincode can still be read.
_SPELLED = re.compile(
    rf"(?<!\w)(?:{_DIGIT_WORDS}|\d)(?:[\s,.-]+(?:{_DIGIT_WORDS}|\d)){{7,}}(?!\w)", re.IGNORECASE
)


def _card(match: re.Match[str]) -> str:
    """A run of digits is a card only if its check digit fits (Luhn)."""
    digits = [int(c) for c in match[0] if c.isdigit()][::-1]
    total = sum(digits[::2]) + sum(sum(divmod(2 * d, 10)) for d in digits[1::2])
    return "[card hidden]" if total % 10 == 0 else match[0]


#: In order: an email holds what looks like a UPI id, and a card what looks like an Aadhaar.
_RULES: tuple[tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]], ...] = (
    (_EMAIL, "[email hidden]"),
    (_UPI, "[UPI id hidden]"),
    (_CARD, _card),
    (_CODE_AFTER, r"\1[code hidden]"),
    (_CODE_BEFORE, r"[code hidden]\1"),
    (_AADHAAR, "[ID number hidden]"),
    (_PAN, "[ID number hidden]"),
    (_PHONE, r"[phone ••\1]"),
    (_LONG, "[number hidden]"),
    (_SPELLED, "[number hidden]"),
)


#: Where a model provider keeps signed, encoded bytes in a message. They must go back unchanged: a
#: digit run inside one looks like a number to mask, and the provider then rejects the request.
OPAQUE = frozenset({"extras", "signature", "thought_signature"})


def mask_text(text: str) -> str:
    """`text` without the private things that have a fixed form. A phone keeps its last digit."""
    for pattern, hidden in _RULES:
        text = pattern.sub(hidden, text)
    return text


def mask(value: Any) -> Any:
    """A copy of a JSON-like value with every string masked."""
    if isinstance(value, str):
        return mask_text(value)
    if isinstance(value, Mapping):
        return {k: v if k in OPAQUE else mask(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [mask(item) for item in value]
    return value
