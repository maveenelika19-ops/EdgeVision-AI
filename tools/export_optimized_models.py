"""Export YOLO11 models for faster local inference.

Examples:
  python tools/export_optimized_models.py --format onnx
  python tools/export_optimized_models.py --format engine --half

TensorRT Engine export requires an NVIDIA GPU, NVIDIA driver, CUDA and
TensorRT installed on this machine. Engine files are hardware-specific.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ultralytics import YOLO


PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]
OUTPUT_DIRECTORY = PROJECT_DIRECTORY / "models" / "optimized"


def main() -> int:
    parser = argparse.ArgumentParser(description="Export YOLO11 to ONNX or TensorRT.")
    parser.add_argument("--model", default="yolo11n.pt", help="YOLO .pt model path")
    parser.add_argument("--format", choices=("onnx", "engine"), required=True)
    parser.add_argument("--imgsz", type=int, default=640, help="Inference/export image size")
    parser.add_argument("--half", action="store_true", help="Use FP16 (TensorRT NVIDIA GPU only)")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = PROJECT_DIRECTORY / model_path
    if not model_path.exists():
        print(f"Model not found: {model_path}", file=sys.stderr)
        return 1

    if args.format == "engine":
        try:
            import torch
            import tensorrt  # noqa: F401
        except ImportError as error:
            print("TensorRT export needs CUDA-enabled PyTorch and the TensorRT Python package.", file=sys.stderr)
            print(f"Missing requirement: {error.name}", file=sys.stderr)
            return 2
        if not torch.cuda.is_available():
            print("TensorRT export needs an NVIDIA CUDA GPU. CUDA is not available.", file=sys.stderr)
            return 2

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(model_path))
    exported_file = model.export(
        format=args.format,
        imgsz=args.imgsz,
        half=args.half if args.format == "engine" else False,
        simplify=args.format == "onnx",
        dynamic=args.format == "onnx",
        device=0 if args.format == "engine" else None,
    )
    exported_path = Path(exported_file)
    final_path = OUTPUT_DIRECTORY / exported_path.name
    if exported_path.resolve() != final_path.resolve():
        final_path.write_bytes(exported_path.read_bytes())
    print(f"Export complete: {final_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
