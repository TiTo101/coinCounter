"""
Process the two downloaded Kaggle datasets into data/labeled/ for YOLOv8 training.

Dataset structures found:
  janstaffa:       data/raw/janstaffa_euro_coins/images/*.jpg
                   data/raw/janstaffa_euro_coins/labels/*.txt
                   → 8 classes (0-7), all Euro coins, use as-is.

  davidemartinelli: data/raw/davidemartinelli_euro_coins/org_data/{train,test}/
                   → images + .txt side by side, 12 classes.
                   → Classes 4-11 = Euro coins, 0-3 = Euro bills → skip bills.

Usage:
    python scripts/process_datasets.py
"""

import random
import shutil
from pathlib import Path

import yaml

TARGET_CLASSES = ["1c", "2c", "5c", "10c", "20c", "50c", "1e", "2e"]

# Davidemartinelli: confirmed class mapping (0-3 = bills → skip, 4-11 = coins reversed)
DAVIDEMARTINELLI_REMAP = {
    4: 7,   # 2€  → 2e
    5: 6,   # 1€  → 1e
    6: 5,   # 50c → 50c
    7: 4,   # 20c → 20c
    8: 3,   # 10c → 10c
    9: 2,   # 5c  → 5c
    10: 1,  # 2c  → 2c
    11: 0,  # 1c  → 1c
    # 0–3 = Euro bills → not in REMAP → skipped
}

DATA_DIR  = Path("data")
RAW_DIR   = DATA_DIR / "raw"
LABEL_DIR = DATA_DIR / "labeled"
IMG_EXTS  = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS    = ("train", "valid", "test")
SPLIT_RATIOS = (0.70, 0.20, 0.10)

random.seed(42)


def setup_dirs():
    for split in SPLITS:
        (LABEL_DIR / split / "images").mkdir(parents=True, exist_ok=True)
        (LABEL_DIR / split / "labels").mkdir(parents=True, exist_ok=True)


def assign_split(files: list[Path]) -> dict[str, list[Path]]:
    files = files.copy()
    random.shuffle(files)
    n  = len(files)
    t  = int(n * SPLIT_RATIOS[0])
    v  = int(n * (SPLIT_RATIOS[0] + SPLIT_RATIOS[1]))
    return {"train": files[:t], "valid": files[t:v], "test": files[v:]}


def copy(img: Path, lbl_text: str, split: str, prefix: str):
    stem = f"{prefix}_{img.stem}"
    shutil.copy(img, LABEL_DIR / split / "images" / (stem + img.suffix))
    (LABEL_DIR / split / "labels" / (stem + ".txt")).write_text(lbl_text)


def filter_labels_janstaffa(txt: str) -> str | None:
    """Janstaffa: all 8 classes are coins, pass through unchanged."""
    lines = [l for l in txt.strip().splitlines() if l.strip()]
    return "\n".join(lines) if lines else None


def filter_labels_davidemartinelli(txt: str) -> str | None:
    """Davidemartinelli: remap coin classes, drop bill classes (0-3)."""
    lines = []
    for line in txt.strip().splitlines():
        parts = line.split()
        if not parts:
            continue
        src_idx = int(parts[0])
        tgt_idx = DAVIDEMARTINELLI_REMAP.get(src_idx)
        if tgt_idx is None:
            continue  # bill class — skip
        lines.append(f"{tgt_idx} " + " ".join(parts[1:]))
    return "\n".join(lines) if lines else None


# ── Dataset 1: janstaffa ──────────────────────────────────────────────────────
# Structure: images/*.jpg  +  labels/*.txt  (all 8 classes are Euro coins)

def process_janstaffa() -> int:
    root = RAW_DIR / "janstaffa_euro_coins"
    img_dir = root / "images"
    lbl_dir = root / "labels"

    pairs = []
    for img in sorted(img_dir.glob("*")):
        if img.suffix.lower() not in IMG_EXTS:
            continue
        lbl = lbl_dir / (img.stem + ".txt")
        if not lbl.exists():
            continue
        filtered = filter_labels_janstaffa(lbl.read_text())
        if filtered:
            pairs.append((img, filtered))

    split_map = assign_split([p[0] for p in pairs])
    img_to_label = {img: lbl for img, lbl in pairs}

    kept = 0
    for split, imgs in split_map.items():
        for img in imgs:
            copy(img, img_to_label[img], split, "janstaffa")
            kept += 1

    print(f"  janstaffa   : {kept} images → train/valid/test")
    return kept


# ── Dataset 2: davidemartinelli ───────────────────────────────────────────────
# Structure: org_data/{train,test}/ with images and .txt files side by side.
# Classes 4-11 = coins, 0-3 = bills (skip bills).

def process_davidemartinelli() -> int:
    root = RAW_DIR / "davidemartinelli_euro_coins" / "org_data"
    kept = 0
    skipped = 0

    # Collect all images from train + test, then re-split ourselves
    all_pairs: list[tuple[Path, str]] = []
    for subset in ("train", "test"):
        subset_dir = root / subset
        if not subset_dir.exists():
            continue
        for img in sorted(subset_dir.glob("*")):
            if img.suffix.lower() not in IMG_EXTS:
                continue
            lbl = subset_dir / (img.stem + ".txt")
            if not lbl.exists():
                skipped += 1
                continue
            filtered = filter_labels_davidemartinelli(lbl.read_text())
            if filtered:
                all_pairs.append((img, filtered))
            else:
                skipped += 1  # bill image

    split_map = assign_split([p[0] for p in all_pairs])
    img_to_label = {img: lbl for img, lbl in all_pairs}

    for split, imgs in split_map.items():
        for img in imgs:
            copy(img, img_to_label[img], split, "davidemartinelli")
            kept += 1

    print(f"  davidemartinelli: {kept} images kept, {skipped} skipped (no label / bills only)")
    return kept


# ── dataset.yaml ─────────────────────────────────────────────────────────────

def write_yaml(total: int):
    config = {
        "path":  str(LABEL_DIR.resolve()),
        "train": "train/images",
        "val":   "valid/images",
        "test":  "test/images",
        "nc":    len(TARGET_CLASSES),
        "names": TARGET_CLASSES,
    }
    out = DATA_DIR / "dataset.yaml"
    with open(out, "w") as f:
        yaml.dump(config, f, default_flow_style=False)
    print(f"\n  Wrote {out}")
    print(f"  Total images: {total}")


def main():
    setup_dirs()
    print("Processing datasets ...\n")
    total  = process_janstaffa()
    total += process_davidemartinelli()
    write_yaml(total)
    print("\nDone. Next: python training/train.py")


if __name__ == "__main__":
    main()
