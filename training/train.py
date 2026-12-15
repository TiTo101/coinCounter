"""
Fine-tunes a pretrained YOLO model on a custom Euro coin dataset.

Usage:
    python training/train.py
    python training/train.py --model yolo26s.pt --epochs 50 --name coin_detector
"""

import argparse
from pathlib import Path
from ultralytics import YOLO

DATASET_YAML = Path("data/dataset.yaml")
RUNS_DIR = Path("runs/detect")


def main():
    parser = argparse.ArgumentParser(description="Train CoinDetector")
    parser.add_argument("--model", default="yolov8s.pt", help="Base model: yolov8s.pt (best) | yolo26s.pt")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--name", default="euro_coins", help="Name of the training run")
    args = parser.parse_args()
    if not DATASET_YAML.exists():
        raise FileNotFoundError(
            f"{DATASET_YAML} not found. Run scripts/download_kaggle.py and process_datasets.py first."
        )

    # load pretrained model
    model = YOLO(args.model)
    print(f"Start training {args.model} for {args.epochs} epochs")

    # freezing the backbone (freeze=10) was tested and performed worse (71.0% vs. 74.3% exact-total accuracy), so all layers are trained
    model.train(
        data=str(DATASET_YAML),
        epochs=args.epochs,
        lr0=0.001,  # lower than default (0.01) so that pretrained features are intact when training all layers
        lrf=0.01,  # final learning rate is lrf x lr0
        warmup_epochs=3,  # gradually increase learning rate at the start of training
        batch=8,  # small enough to fit in GPU memory on Mac
        cache=True,  # keeping images in RAM to increase training speed
        patience=15,  # early stopping after 15 epochs with no improvement
        device="mps",  # use Metal Performance Shaders on macOS for GPU acceleration
        project=str(RUNS_DIR),
        name=args.name,
        exist_ok=True, # overwrite existing run with the same name if it exists
        cos_lr=True  # learning rate decreases following a cosine curve
    )
    # ultralytics nests runs under runs/detect/runs/detect
    print(f"Best model saved to {model.trainer.best}")


if __name__ == "__main__":
    main()
