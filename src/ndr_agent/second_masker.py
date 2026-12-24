"""A second address finder that hides what the first one misses.

The model is `newmean-ai/pii-large` (Apache-2.0, 15 MB), run here: nothing is sent anywhere. Off
unless `NDR_NEWMEAN_MODEL` names the folder holding `model_q4e.onnx`, `tokenizer.json` and
`config.json`; used with `NDR_PII_MODEL`. Only its ADDRESS label is used: the others also hid plain
replies such as "yes, okay" in Tamil.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Callable
from pathlib import Path

from ndr_agent.redact import Span, without_city

#: How likely a token has to be part of an address. Low, to miss less.
CUTOFF = 0.2
_WINDOW, _STRIDE = 254, 190
_EDGES = " \t\n,.;:-।"


class SecondMasker:
    """`masker(text)` gives the spans of `first`, plus what only this model finds."""

    def __init__(self, folder: str | Path, first: Callable[[str], list[Span]]) -> None:
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        folder = Path(folder)
        self._np = np
        self._first = first
        self._tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self._address = [i for i, tag in enumerate(config["tags"]) if tag.endswith("-ADDRESS")]
        self._session = ort.InferenceSession(
            str(folder / "model_q4e.onnx"), providers=["CPUExecutionProvider"]
        )
        self._cached = functools.lru_cache(maxsize=4096)(self._find)

    def __call__(self, text: str) -> list[Span]:
        return self._cached(text)

    def _find(self, text: str) -> list[Span]:
        spans = list(self._first(text))
        covered = {i for start, end, _ in spans for i in range(start, end)}
        for start, end in self._addresses(text):
            # Only the parts the first finder left, so no two spans overlap.
            piece: list[int] = []
            for i in range(start, end + 1):
                if i < end and i not in covered:
                    piece.append(i)
                    continue
                words = text[piece[0] : piece[-1] + 1] if piece else ""
                # The city stays readable: hidden, the LLM would take the order's old one.
                hidden = without_city(words.strip(_EDGES))
                if any(c.isalnum() for c in hidden):
                    at = piece[0] + len(words) - len(words.lstrip(_EDGES))
                    spans.append((at, at + len(hidden), "ADDRESS"))
                piece = []
        return sorted(spans)

    def _addresses(self, text: str) -> list[tuple[int, int]]:
        if not text.strip():
            return []
        encoded = self._tokenizer.encode(text)
        # The model reads 256 tokens at a time, the first and last marking the ends.
        first, *inner, last = zip(encoded.ids, encoded.offsets, strict=True)
        found: set[tuple[int, int]] = set()
        for at in range(0, max(1, len(inner)), _STRIDE):
            window = [first, *inner[at : at + _WINDOW], last]
            ids = self._np.array([[i for i, _ in window]], dtype=self._np.int64)
            feed = {"input_ids": ids, "attention_mask": self._np.ones_like(ids)}
            logits = self._session.run(None, feed)[0][0]
            odds = self._np.exp(logits - logits.max(-1, keepdims=True))
            odds /= odds.sum(-1, keepdims=True)
            for (_, (start, end)), row in zip(window, odds, strict=True):
                if end > start and sum(row[i] for i in self._address) > CUTOFF:
                    found.add((start, end))
        merged: list[tuple[int, int]] = []
        for start, end in sorted(found):
            if merged and start - merged[-1][1] <= 1:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        return merged
