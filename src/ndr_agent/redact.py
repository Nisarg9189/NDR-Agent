"""Find addresses, pincodes and names in a message with a local model, so they can be hidden from the LLM.

The model is `altslate/indic-pii-redactor-base` (Apache-2.0), its int8 ONNX file, run here: nothing
is sent anywhere. Off unless `NDR_PII_MODEL` names the folder holding `model_quantized.onnx`,
`tokenizer.json` and `config.json`, and needs `uv sync --extra pii`.

It is not complete: a landmark mentioned on its own is usually not found. With an address parser
(`address_parser.py`) a landmark inside an address gets a placeholder of its own.
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Callable
from pathlib import Path

#: (start, end, "ADDRESS", "LANDMARK", "PINCODE" or "NAME").
Span = tuple[int, int, str]

_PINCODE = re.compile(r"(?<!\d)[1-9]\d{5}(?!\d)")
#: A city alone does not identify anyone, and the TMS needs it as its own field.
#: Each spelling, with the name the TMS uses.
CITIES = {
    spelling: names[0]
    for names in (
        ("Ahmedabad",),
        ("Bengaluru", "Bangalore", "बेंगलुरु", "பெங்களூரு"),
        ("Chennai", "चेन्नई", "சென்னை"),
        ("Coimbatore", "कोयंबटूर", "கோயம்புத்தூர்"),
        ("Delhi", "New Delhi", "दिल्ली", "नई दिल्ली", "டெல்லி"),
        ("Hyderabad", "हैदराबाद", "ஹைதராபாத்"),
        ("Indore",),
        ("Jaipur", "जयपुर", "ஜெய்ப்பூர்"),
        ("Kolkata",),
        ("Lucknow", "लखनऊ", "லக்னோ"),
        ("Mumbai", "मुंबई", "மும்பை"),
        ("Nagpur",),
        ("Patna", "पटना", "பாட்னா"),
        ("Pune", "पुणे", "புனே"),
        ("Surat",),
    )
    for spelling in (name.lower() for name in names)
}
_PIN_WORDS = r"(?:pin\s*code|pin|पिन\s*कोड|பின்\s*கோடு)"
_JOINERS = " \t\n,.-/#:;।"
_BREAKS = ",;:\n।"


#: A city or the word "pincode" at the end of a piece, on its own.
_TRAILING = re.compile(
    rf"(?:^|(?<=[{re.escape(_JOINERS)}]))(?:{'|'.join(CITIES)}|{_PIN_WORDS})$", re.IGNORECASE
)


class AddressRedactor:
    """`redactor(text)` gives the spans to hide."""

    def __init__(
        self,
        folder: str | Path,
        landmark: Callable[[str], tuple[int, int] | None] | None = None,
    ) -> None:
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        folder = Path(folder)
        self._np = np
        self._landmark = landmark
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
        found = self._labelled(text)
        spans = tidy(text, [f for f in found if f[2] in ("ADDRESS", "PINCODE")])
        if self._landmark:
            spans = apart(text, spans, self._landmark(text))
        return with_names(text, spans, [(a, b) for a, b, kind in found if kind == "PERSON"])

    def names(self, text: str) -> list[tuple[int, int]]:
        """Where people are named, in the model's pieces. A surname before an address is often
        labelled as part of it, so what directly follows a name counts too: `with_names` drops the
        pieces that did turn out to be the address."""
        people: list[tuple[int, int]] = []
        for start, end, kind in self._labelled(text) if text.strip() else []:
            follows = bool(people) and not text[people[-1][1] : start].strip()
            if kind == "PERSON" or (kind == "ADDRESS" and follows):
                people.append((start, end))
        return people

    def _labelled(self, text: str) -> list[Span]:
        encoded = self._tokenizer.encode(text)
        feed = {
            "input_ids": self._np.array([encoded.ids], dtype=self._np.int64),
            "attention_mask": self._np.array([encoded.attention_mask], dtype=self._np.int64),
        }
        logits = self._session.run(None, {name: feed[name] for name in self._inputs})[0][0]
        return [
            (start, end, self._labels[int(label)][2:])
            for (start, end), label in zip(encoded.offsets, logits.argmax(-1), strict=False)
            if end > start and self._labels[int(label)] != "O"
        ]


def tidy(text: str, found: list[Span]) -> list[Span]:
    """Join the model's pieces, add every six-digit pincode, and leave city names readable."""
    pins = [(m.start(), m.end(), "PINCODE") for m in _PINCODE.finditer(text)]
    covered = [False] * len(text)
    for start, end, _kind in pins:
        covered[start:end] = [True] * (end - start)
    merged: list[list] = []
    for start, end in sorted(_whole_words(text, start, end) for start, end, _kind in found):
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
        end = start + len(without_city(text[start:end]))
        if end > start:
            spans.append((start, end, kind))
    return sorted(spans)


def with_names(text: str, spans: list[Span], people: list[tuple[int, int]]) -> list[Span]:
    """`spans` and the people named outside them: "Shanti" in "Shanti Apartments" is no person."""
    merged: list[list[int]] = []
    for start, end in sorted(_whole_words(text, start, end) for start, end in people):
        piece = text[start:end]
        start += len(piece) - len(piece.lstrip(_JOINERS))
        end -= len(piece) - len(piece.rstrip(_JOINERS))
        if end <= start or any(start < b and a < end for a, b, _ in spans):
            continue
        if merged and not text[merged[-1][1] : start].strip():
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return sorted([*spans, *((start, end, "NAME") for start, end in merged)])


def without_city(piece: str) -> str:
    """ "Sector 21, Pune, pincode" gives "Sector 21"."""
    while (trimmed := _TRAILING.sub("", piece).rstrip(_JOINERS)) != piece:
        piece = trimmed
    return piece


def city_at_end(line: str) -> tuple[str, str]:
    """`line` without a city named after its last comma, and that city's TMS name, or ""."""
    head, comma, last = line.rpartition(",")
    city = CITIES.get(last.strip(_JOINERS).lower(), "") if comma else ""
    return (head.rstrip(_JOINERS), city) if city else (line, "")


def apart(text: str, spans: list[Span], landmark: tuple[int, int] | None) -> list[Span]:
    """`spans` with the landmark hidden on its own, so the LLM can tell which field it goes in.

    A word or two between the landmark and the nearest comma ("near", "ke paas") stays readable.
    """
    if landmark is None:
        return spans
    low, high = landmark
    result: list[Span] = []
    for start, end, kind in spans:
        first, last = max(start, low), min(end, high)
        if kind != "ADDRESS" or first >= last:
            result.append((start, end, kind))
            continue
        before = max([start, *(text.rfind(c, start, first) + 1 for c in _BREAKS)])
        after = min([end, *(at for c in _BREAKS if (at := text.find(c, last, end)) >= 0)])
        head = before if _joining_words(text[before:first]) else first
        tail = after if _joining_words(text[last:after]) else last
        for a, b, name in ((start, head, kind), (first, last, "LANDMARK"), (tail, end, kind)):
            piece = text[a:b]
            left = a + len(piece) - len(piece.lstrip(_JOINERS))
            right = b - (len(piece) - len(piece.rstrip(_JOINERS)))
            if right > left:
                result.append((left, right, name))
    return result


def _joining_words(piece: str) -> bool:
    return len(piece.split()) <= 2 and not any(c.isdigit() for c in piece)


def _whole_words(text: str, start: int, end: int) -> tuple[int, int]:
    """The model marks pieces of words: "1" in "B-17". Widen to whole words, so none is left over."""

    def inside(at: int) -> bool:
        # A word runs from one space or comma to the next, so "B-17" is one.
        pair = text[at - 1 : at + 1]
        return len(pair) == 2 and not any(c.isspace() or c in ",;:।()" for c in pair)

    while start and inside(start):
        start -= 1
    while inside(end):
        end += 1
    return start, end
