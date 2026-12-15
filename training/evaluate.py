"""
Evaluates a trained model the way the app uses it: for each image,
it compares the predicted total € value to the ground truth.

Usage:
    python training/evaluate.py
    python training/evaluate.py --weights runs/detect/runs/detect/euro_coins/weights/best.pt
"""

import argparse
from pathlib import Path
from ultralytics import YOLO

DEFAULT_WEIGHTS = Path("runs/detect/runs/detect/euro_coins/weights/best.pt")
DATA_LABELED = Path("data/labeled")
COIN_CENTS: dict[str, int] = {
    "1c":  1,
    "2c":  2,
    "5c":  5,
    "10c": 10,
    "20c": 20,
    "50c": 50,
    "1e":  100,
    "2e":  200,
}

# Same as CoinDetector.sureConfidence in the app
CONFIDENCE_THRESHOLD = 0.70


def eval_euro_detection(model: YOLO, conf: float = CONFIDENCE_THRESHOLD):
    """
    Prints exact-total accuracy, mean absolute error (MAE), and per coin type count recall on the test split.
    """
    img_dir = DATA_LABELED / "test" / "images"
    label_dir = DATA_LABELED / "test" / "labels"
    class_names = [model.names[i] for i in range(len(model.names))]
    images = sorted(p for p in img_dir.iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        raise SystemExit("No images found in the test set.")
    exact = 0
    abs_errors: list[int] = []
    class_correct = {c: 0 for c in class_names}
    class_total = {c: 0 for c in class_names}

    for img_path in images:
        # Ground truth: count coins per class for this image
        label_path = label_dir / (img_path.stem + ".txt")
        true_counts = {name: 0 for name in class_names}
        if label_path.exists():
            for line in label_path.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                class_id = int(line.split()[0])
                class_name = class_names[class_id]
                true_counts[class_name] += 1

        # Predictions for each image
        result = model(img_path, conf=conf, verbose=False)[0]
        pred_counts = {name: 0 for name in class_names}
        for cls_id in result.boxes.cls:
            class_name = class_names[int(cls_id)]
            pred_counts[class_name] += 1

        # Calculate total values in cents
        true_total = sum(COIN_CENTS[name] * count for name, count in true_counts.items())
        pred_total = sum(COIN_CENTS[name] * count for name, count in pred_counts.items())

        if pred_total == true_total:
            exact += 1
        abs_errors.append(abs(pred_total - true_total))

        for class_name in class_names:
            class_total[class_name] += true_counts[class_name]
            # Extra detections don't count as correct hits
            class_correct[class_name] += min(true_counts[class_name], pred_counts[class_name])

    n = len(images)
    mae = sum(abs_errors) / n

    print(f"\n  Exact-total accuracy : {exact}/{n} = {exact / n:.1%}")
    print(f"  Mean abs error (MAE) : €{mae / 100:.3f}")
    print("\n  Per coin type count recall (detected / true):")
    for class_name in class_names:
        tot = class_total[class_name]
        rate = class_correct[class_name] / tot if tot else 0.0
        print(f"    {class_name:<4}: {class_correct[class_name]:>4} / {tot:<4} = {rate:.1%}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLO CoinCounter model")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS,
                        help="Path to model weights (.pt file)")
    args = parser.parse_args()

    if not args.weights.exists():
        raise FileNotFoundError(f"Model weights not found at {args.weights}. Train the model first or specify a valid path.")

    model = YOLO(str(args.weights))
    eval_euro_detection(model)


if __name__ == "__main__":
    main()
