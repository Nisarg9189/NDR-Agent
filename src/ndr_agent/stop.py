"""Is a message a plain "stop messaging me"? Checked in code, before any model call.

Only unmistakable forms: "stop wasting my time" is anger, not an opt-out, and the model judges
other wordings.
"""

from __future__ import annotations

import re

_STOP = re.compile(
    r"^\W*(?:please\s+)?(?:stop|unsubscribe|स्टॉप|बंद करो|நிறுத்து|நிறுத்துங்கள்)\W*$"
    r"|\bstop\s+(?:messaging|texting|sending)\b"
    r"|\b(?:do\s*n[o']t|don.t)\s+(?:message|text)\s+me\b"
    r"|\bmessage\s+(?:mat|band)\s+(?:karo|kro|bhejo)\b"
    r"|\bbhejna\s+band\s+(?:karo|kro|karein)\b",
    re.IGNORECASE,
)


def is_stop(text: str) -> bool:
    return bool(_STOP.search(text.strip()))
