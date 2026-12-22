"""Masking for anything the harness keeps or shows: customer phone numbers never go to storage.

Only phone numbers are masked. Names and street addresses cannot be told apart from other text by a
pattern, so callers keep them out of event text and data.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

# An Indian mobile number, with or without +91, spaces or hyphens. `\d` also covers Devanagari and
# Tamil digits. The look-arounds keep AWBs, NDR ids and longer numbers untouched.
_PHONE = re.compile(r"(?<![\w.])(?:\+?91[\s-]?)?[6-9६-९௬-௯](?:[\s-]?\d){8}[\s-]?(\d)(?![\w]|\.\d)")


def mask_text(text: str) -> str:
    """`text` with each phone number replaced by its last digit behind a mask."""
    return _PHONE.sub(lambda match: f"[phone ••{match.group(1)}]", text)


def mask(value: Any) -> Any:
    """A copy of a JSON-like value with every string masked."""
    if isinstance(value, str):
        return mask_text(value)
    if isinstance(value, Mapping):
        return {key: mask(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [mask(item) for item in value]
    return value
