"""Find the landmark inside a message with a local address parser, so it can be hidden apart.

The model is `altslate/indian-address-parser-small` (Apache-2.0), its fp16 ONNX file, run here:
nothing is sent anywhere. Off unless `NDR_ADDRESS_MODEL` names the folder holding
`model_fp16.onnx`, `tokenizer.json` and `config.json`; used together with `NDR_PII_MODEL`.

Its authors tested English, Hinglish and Hindi, not Tamil, and it misses some landmarks: those stay
part of the street line.
"""

from __future__ import annotations

import json
from pathlib import Path


class LandmarkFinder:
    """`finder(text)` gives the landmark's (start, end), or None."""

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
            str(folder / "model_fp16.onnx"), providers=["CPUExecutionProvider"]
        )
        self._inputs = [i.name for i in self._session.get_inputs()]

    def __call__(self, text: str) -> tuple[int, int] | None:
        encoded = self._tokenizer.encode(text)
        feed = {
            "input_ids": self._np.array([encoded.ids], dtype=self._np.int64),
            "attention_mask": self._np.array([encoded.attention_mask], dtype=self._np.int64),
        }
        logits = self._session.run(None, {name: feed[name] for name in self._inputs})[0][0]
        found: tuple[int, int] | None = None
        for (start, end), label in zip(encoded.offsets, logits.argmax(-1), strict=False):
            if end <= start or not self._labels[int(label)].endswith("-landmark"):
                continue
            if found is None:
                found = (start, end)
            elif not text[found[1] : start].strip(" .-"):
                found = (found[0], end)
        return found
