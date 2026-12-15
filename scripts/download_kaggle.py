"""
Download Euro coin datasets from Kaggle and prepare them for YOLOv8 training.

Datasets:
  - janstaffa/euro-coins-dataset        (classification: individual coin images per class)
  - davidemartinelli710/euro-coins-and-bills (includes bills — only coins filtered out)

Setup (one-time):
  1. Go to https://www.kaggle.com → Account → API → Create New Token
  2. Move the downloaded kaggle.json to ~/.kaggle/kaggle.json
  3. chmod 600 ~/.kaggle/kaggle.json

Then run:
  python scripts/download_kaggle.py

"""

import os
import shutil
from pathlib import Path

import yaml

TARGET_CLASSES = ["1c", "2c", "5c", "10c", "20c", "50c", "1e", "2e"]
CLASS_TO_IDX   = {c: i for i, c in enumerate(TARGET_CLASSES)}

# Maps various class name spellings found in dataset yaml files → canonical class name
CLASS_NAME_MAP: dict[str, str] = {
    "1c": "1c",   "1cent": "1c",   "1_cent": "1c",   "1-cent": "1c",
    "2c": "2c",   "2cent": "2c",   "2_cent": "2c",   "2-cent": "2c",
    "5c": "5c",   "5cent": "5c",   "5_cent": "5c",   "5-cent": "5c",
    "10c": "10c", "10cent": "10c", "10_cent": "10c", "10-cent": "10c",
    "20c": "20c", "20cent": "20c", "20_cent": "20c", "20-cent": "20c",
    "50c": "50c", "50cent": "50c", "50_cent": "50c", "50-cent": "50c",
    "1e":  "1e",  "1euro": "1e",   "1_euro": "1e",   "1eur": "1e",   "1euro": "1e",
    "2e":  "2e",  "2euro": "2e",   "2_euro": "2e",   "2eur": "2e",   "2euro": "2e",
    # numeric-only names (value in cents)
    "1":   "1c",  "2": "2c",  "5": "5c",
    "10":  "10c", "20": "20c", "50": "50c",
    "100": "1e",  "200": "2e",
}

DATA_DIR   = Path("data")
RAW_DIR    = DATA_DIR / "raw"
LABEL_DIR  = DATA_DIR / "labeled"
IMG_EXTS   = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# ── Helpers ──────────────────────────────────────────────────────────────────

def resolve_class(name: str) -> str | None:
    return CLASS_NAME_MAP.get(name.lower().replace(" ", "").replace("_", "").replace("-", ""))


# ── Download ──────────────────────────────────────────────────────────────────

def ensure_kaggle_auth():
    """Map KAGGLE_API_TOKEN (raw key) + KAGGLE_USERNAME into the vars the package needs."""
    token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if token and not os.environ.get("KAGGLE_KEY"):
        import json
        try:
            # Try JSON format first ({"username":...,"key":...})
            parsed = json.loads(token)
            os.environ["KAGGLE_USERNAME"] = parsed["username"]
            os.environ["KAGGLE_KEY"]      = parsed["key"]
        except (json.JSONDecodeError, KeyError):
            # Plain key string — also need username
            username = os.environ.get("KAGGLE_USERNAME", "").strip()
            if not username:
                raise SystemExit(
                    "KAGGLE_API_TOKEN is set as a raw key but KAGGLE_USERNAME is missing.\n"
                    "Run: export KAGGLE_USERNAME=your_kaggle_username"
                )
            os.environ["KAGGLE_KEY"] = token


def download(dataset_slug: str, dest: Path):
    if dest.exists() and any(dest.rglob("*")):
        print(f"  [skip] {dest} already exists")
        return
    ensure_kaggle_auth()
    import kaggle
    dest.mkdir(parents=True, exist_ok=True)
    print(f"  Downloading {dataset_slug} ...")
    kaggle.api.authenticate()
    kaggle.api.dataset_download_files(dataset_slug, path=str(dest), unzip=True, quiet=False)
    print(f"  Saved to {dest}")


# ── Processing ────────────────────────────────────────────────────────────────


def process_flat_with_yolo_labels(root: Path, prefix: str) -> int:
    """
    Handles datasets that already have YOLO .txt labels alongside images.
    Only keeps annotations whose class names map to Euro coins.
    """
    kept = 0
    img_dirs = list(root.rglob("images"))
    if not img_dirs:
        img_dirs = [root]

    for img_dir in img_dirs:
        lbl_dir = img_dir.parent / "labels"
        if not lbl_dir.exists():
            continue

        # Find data.yaml to get class names
        yaml_candidates = list(img_dir.parent.glob("*.yaml")) + list(root.glob("*.yaml"))
        src_classes: list[str] = []
        for yp in yaml_candidates:
            with open(yp) as f:
                meta = yaml.safe_load(f)
            src_classes = meta.get("names", [])
            if src_classes:
                break

        split_name = img_dir.parent.name if img_dir.parent.name in ("train", "valid", "test") else "train"

        for img_path in img_dir.glob("*"):
            if img_path.suffix.lower() not in IMG_EXTS:
                continue
            lbl_path = lbl_dir / (img_path.stem + ".txt")
            if not lbl_path.exists():
                continue

            new_lines = []
            reject = False
            for line in lbl_path.read_text().strip().splitlines():
                parts = line.split()
                if not parts:
                    continue
                src_idx = int(parts[0])
                raw_name = src_classes[src_idx] if src_idx < len(src_classes) else str(src_idx)
                canonical = resolve_class(raw_name)
                if canonical is None:
                    reject = True
                    break
                new_lines.append(f"{CLASS_TO_IDX[canonical]} " + " ".join(parts[1:]))

            if reject or not new_lines:
                continue

            shutil.copy(img_path, LABEL_DIR / split_name / "images" / f"{prefix}_{img_path.name}")
            dest_lbl = LABEL_DIR / split_name / "labels" / f"{prefix}_{img_path.stem}.txt"
            dest_lbl.write_text("\n".join(new_lines))
            kept += 1

    return kept


def inspect_and_process(raw_path: Path, prefix: str) -> int:
    """Auto-detect dataset structure and process accordingly."""
    if any(raw_path.rglob("labels")):
        print(f"  Detected: YOLO label format")
        return process_flat_with_yolo_labels(raw_path, prefix)
    else:
        print(f"  [warn] Could not detect YOLO label structure in {raw_path}. Manual inspection needed.")
        return 0


# ── Main ──────────────────────────────────────────────────────────────────────

def write_dataset_yaml():
    config = {
        "path": str(LABEL_DIR.resolve()),
        "train": "train/images",
        "val":   "valid/images",
        "test":  "test/images",
        "nc":    len(TARGET_CLASSES),
        "names": TARGET_CLASSES,
    }
    out = DATA_DIR / "dataset.yaml"
    with open(out, "w") as f:
        yaml.dump(config, f, default_flow_style=False)
    print(f"\nWrote {out}")


def main():
    for split in ("train", "valid", "test"):
        (LABEL_DIR / split / "images").mkdir(parents=True, exist_ok=True)
        (LABEL_DIR / split / "labels").mkdir(parents=True, exist_ok=True)

    datasets = [
        ("janstaffa/euro-coins-dataset",               RAW_DIR / "janstaffa_euro_coins"),
        ("davidemartinelli710/euro-coins-and-bills",   RAW_DIR / "davidemartinelli_euro_coins"),
    ]

    total = 0
    for slug, dest in datasets:
        print(f"\n=== {slug} ===")
        download(slug, dest)
        prefix = dest.name
        kept = inspect_and_process(dest, prefix)
        print(f"  → {kept} images added to data/labeled/")
        total += kept

    write_dataset_yaml()
    print(f"\nDone. {total} Euro-only images ready.")
    print("Next: python training/train.py")


if __name__ == "__main__":
    main()
