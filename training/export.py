"""Exports a trained YOLO model to CoreML format for iOS deployment.

Copy the resulting best.mlpackage into ios_app/CoinCounter/CoinCounter and keep the name.
Xcode generates the Swift class `best` from it, which is used in CoinDetector.swift.

Usage:
    python training/export.py
    python training/export.py --weights runs/detect/runs/detect/euro_coins/weights/best.pt
"""

import argparse
from pathlib import Path
from ultralytics import YOLO

DEFAULT_WEIGHTS = Path("runs/detect/runs/detect/euro_coins/weights/best.pt")


def main():
    parser = argparse.ArgumentParser(description="Export ML model to CoreML for iOS deployment")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Path to model weights (.pt file)")
    args = parser.parse_args()

    if not args.weights.exists():
        raise FileNotFoundError(f"Weights not found: {args.weights}. Run train.py first.")

    model = YOLO(str(args.weights))
    out = model.export(
        format="coreml",
        imgsz=640,  # Image size must match the input size used during training
        nms=True  # Removes overlapping boxes inside the model, so Vision returns VNRecognizedObjectObservation directly
    )
    print(f"Export complete: {out}")


if __name__ == "__main__":
    main()
