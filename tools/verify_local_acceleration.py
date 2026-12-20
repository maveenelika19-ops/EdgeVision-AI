"""Verify the locally exported ONNX models and the active AMD DirectML provider."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]
MODEL_DIRECTORY = PROJECT_DIRECTORY / "models" / "optimized"
MODELS = ("yolo11n_320.onnx", "yolo11s.onnx", "yolo11m.onnx")


def input_shape(session: ort.InferenceSession) -> tuple[int, int, int, int]:
    shape = session.get_inputs()[0].shape
    return tuple(value if isinstance(value, int) else 640 for value in shape)  # type: ignore[return-value]


def main() -> int:
    providers = ort.get_available_providers()
    if "DmlExecutionProvider" not in providers:
        print("FAIL: DirectML is unavailable. Current providers:", providers)
        return 1

    print("DirectML provider: OK")
    for name in MODELS:
        model_path = MODEL_DIRECTORY / name
        if not model_path.exists():
            print(f"SKIP: {name} is not exported.")
            continue
        options = ort.SessionOptions()
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["DmlExecutionProvider", "CPUExecutionProvider"],
        )
        shape = input_shape(session)
        tensor = np.zeros(shape, dtype=np.float32)
        started = time.perf_counter()
        outputs = session.run(None, {session.get_inputs()[0].name: tensor})
        elapsed_ms = (time.perf_counter() - started) * 1000
        print(
            f"PASS: {name} | provider={session.get_providers()[0]} | "
            f"input={shape} | output={outputs[0].shape} | first-run={elapsed_ms:.1f} ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
