"""
Fine-tune YOLOv8s on Indian Driving Dataset (IDD) + Pothole / Speed-Breaker / Micro-Hazard labels
and export to models/yolov8_indian_hazards.onnx for DashSim RTX 4050 inference.

Usage (requires torch with CUDA, ultralytics, and dataset YAML):
  python scripts/train_indian_hazards_yolo.py --data data/indian_hazards.yaml --epochs 45
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom Indian micro-hazard YOLOv8s ONNX weights.")
    parser.add_argument("--data", type=str, required=True, help="Path to merged IDD + Pothole/SpeedBump YOLO data.yaml")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "ultralytics + PyTorch CUDA required to fine-tune weights. "
            "Install via: pip install torch torchvision ultralytics --index-url https://download.pytorch.org/whl/cu124"
        ) from exc

    model = YOLO("yolov8s.pt")
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        project="runs/indian_hazards",
        name="yolov8s_indian",
    )
    exported = Path(model.export(format="onnx", imgsz=args.imgsz, simplify=True))
    target = Path(__file__).resolve().parent.parent / "models" / "yolov8_indian_hazards.onnx"
    target.write_bytes(exported.read_bytes())
    print(f"Exported custom Indian hazard weights -> {target}")


if __name__ == "__main__":
    main()
