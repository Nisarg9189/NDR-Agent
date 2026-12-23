"""Find addresses and pincodes in a message with a local model, so they can be hidden from the LLM.

The model is `altslate/indic-pii-redactor-base` (Apache-2.0), its int8 ONNX file, run here: nothing
is sent anywhere. Off unless `NDR_PII_MODEL` names the folder holding `model_quantized.onnx`,
`tokenizer.json` and `config.json`, and needs `uv sync --extra pii`.

It is not complete: a landmark mentioned on its own is usually not found.
"""

from __future__ import annotations

import functools
import json
import re
from pathlib import Path

#: (start, end, "ADDRESS" or "PINCODE").
Span = tuple[int, int, str]

_PINCODE = re.compile(r"(?<!\d)[1-9]\d{5}(?!\d)")
#: A city alone does not identify anyone, and the TMS needs it as its own field.
CITIES = (
    "ahmedabad bengaluru bangalore chennai coimbatore delhi hyderabad indore jaipur kolkata "
    "lucknow mumbai nagpur patna pune surat "
    "बेंगलुरु चेन्नई दिल्ली हैदराबाद जयपुर लखनऊ मुंबई पटना पुणे कोयंबटूर "
    "பெங்களூரு சென்னை டெல்லி ஹைதராபாத் ஜெய்ப்பூர் லக்னோ மும்பை பாட்னா புனே கோயம்புத்தூர்"
).split()
_PIN_WORDS = r"(?:pin\s*code|pin|पिन\s*कोड|பின்\s*கோடு)"
_JOINERS = " \t\n,.-/#:;।"


#: A city or the word "pincode" at the end of a piece, on its own.
_TRAILING = re.compile(
    rf"(?:^|(?<=[{re.escape(_JOINERS)}]))(?:{'|'.join(CITIES)}|{_PIN_WORDS})$", re.IGNORECASE
)


class AddressRedactor:
    """`redactor(text)` gives the spans to hide."""

    def __init__(self, folder: str | Path) -> None:
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        folder = Path(folder)
        self._np = np
        self._tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self._labels = {int(i): label for i, label in config["id2label"].items()}
        self._session = ort.InferenceSession(
            str(folder / "model_quantized.onnx"), providers=["CPUExecutionProvider"]
        )
        self._inputs = [i.name for i in self._session.get_inputs()]
        # The whole history is checked on every model call.
        self._cached = functools.lru_cache(maxsize=4096)(self._find)

    def __call__(self, text: str) -> list[Span]:
        return self._cached(text)

    def _find(self, text: str) -> list[Span]:
        if not text.strip():
            return []
        encoded = self._tokenizer.encode(text)
        feed = {
            "input_ids": self._np.array([encoded.ids], dtype=self._np.int64),
            "attention_mask": self._np.array([encoded.attention_mask], dtype=self._np.int64),
        }
        logits = self._session.run(None, {name: feed[name] for name in self._inputs})[0][0]
        found = [
            (start, end, self._labels[int(label)][2:])
            for (start, end), label in zip(encoded.offsets, logits.argmax(-1), strict=False)
            if end > start and self._labels[int(label)][2:] in ("ADDRESS", "PINCODE")
        ]
        return tidy(text, found)


def tidy(text: str, found: list[Span]) -> list[Span]:
    """Join the model's pieces, add every six-digit pincode, and leave city names readable."""
    pins = [(m.start(), m.end(), "PINCODE") for m in _PINCODE.finditer(text)]
    covered = [False] * len(text)
    for start, end, _kind in pins:
        covered[start:end] = [True] * (end - start)
    merged: list[list] = []
    for start, end, _kind in sorted(found):
        if any(covered[start:end]):
            continue  # the pincode pattern has it
        if merged and not text[merged[-1][1] : start].strip(_JOINERS):
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end, "ADDRESS"])
    spans = list(pins)
    for start, end, kind in merged:
        piece = text[start:end]
        start += len(piece) - len(piece.lstrip(_JOINERS))
        end -= len(piece) - len(piece.rstrip(_JOINERS))
        # "Sector 21, Pune, pincode" hides only "Sector 21".
        while end > start:
            trimmed = _TRAILING.sub("", text[start:end]).rstrip(_JOINERS)
            if len(trimmed) == end - start:
                break
            end = start + len(trimmed)
        if end > start:
            spans.append((start, end, kind))
    return sorted(spans)
