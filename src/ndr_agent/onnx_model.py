"""Load a local masking model."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def load(file: Path) -> Any:
    """The model in `file`, run on one thread. By default ONNX starts a thread for each CPU of the
    machine, also when a container may use only a few: on 2 of 16 CPUs that was 10 times slower."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(str(file), options, providers=["CPUExecutionProvider"])
