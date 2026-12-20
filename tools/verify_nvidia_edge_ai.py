"""Check whether a computer is ready to run this project as an NVIDIA Edge AI server.

This script is read-only: it does not install packages, export models, or alter
the current AMD DirectML environment.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path


PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]
MODEL_DIRECTORY = PROJECT_DIRECTORY / "models" / "optimized"


def main() -> int:
    print("NVIDIA Edge AI readiness check")
    print(f"Python: {sys.version.split()[0]}")

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        result = subprocess.run(
            [nvidia_smi, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        print("NVIDIA GPU:", result.stdout.strip() or "detected, but details were unavailable")
    else:
        print("NVIDIA GPU: NOT DETECTED (nvidia-smi is unavailable)")

    try:
        import torch

        print("PyTorch:", torch.__version__)
        print("CUDA available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("CUDA device:", torch.cuda.get_device_name(0))
    except ImportError:
        print("PyTorch: NOT INSTALLED")

    print("TensorRT installed:", importlib.util.find_spec("tensorrt") is not None)
    engines = sorted(MODEL_DIRECTORY.glob("*.engine")) if MODEL_DIRECTORY.exists() else []
    onnx_models = sorted(MODEL_DIRECTORY.glob("*.onnx")) if MODEL_DIRECTORY.exists() else []
    print("ONNX models:", ", ".join(model.name for model in onnx_models) or "none")
    print("TensorRT engines:", ", ".join(model.name for model in engines) or "none")

    ready = nvidia_smi is not None and importlib.util.find_spec("tensorrt") is not None
    print("\nStatus:", "READY FOR TENSORRT EXPORT" if ready else "SETUP REQUIRED")
    if not ready:
        print("Install an NVIDIA driver, CUDA-enabled PyTorch, TensorRT, then run tools/export_optimized_models.py on the NVIDIA PC.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
