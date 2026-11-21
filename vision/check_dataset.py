"""Check a PlantVillage-style dataset folder before training.

Usage:
    python check_dataset.py --data /path/to/Tomato

Prints:
  - Number of classes found
  - Class names (sorted)
  - Image count per class
  - Total image count
  - Any corrupt images (those that cannot be opened by Pillow)
  - A warning if any class has fewer than 20 images

Expected layout:
  <data>/
    ClassName1/
      img001.jpg
      img002.jpg
    ClassName2/
      ...

Exit code 1 if any corrupt images are found so CI catches it.
"""
import argparse
import csv
import os
import sys
from pathlib import Path

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MIN_IMAGES_WARN = 20


def check_dataset(data_dir: str) -> int:
    """Returns number of corrupt files found."""
    root = Path(data_dir)
    if not root.is_dir():
        print(f"ERROR: {data_dir!r} is not a directory.", file=sys.stderr)
        sys.exit(1)

    classes = sorted(
        p.name for p in root.iterdir()
        if p.is_dir() and not p.name.startswith(".")
    )
    if not classes:
        print("ERROR: No class sub-directories found.", file=sys.stderr)
        sys.exit(1)

    print(f"\nDataset root : {root.resolve()}")
    print(f"Classes found: {len(classes)}\n")

    total = 0
    corrupt_files = []
    class_counts = {}

    for cls in classes:
        cls_dir = root / cls
        imgs = [
            f for f in cls_dir.iterdir()
            if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS
        ]
        class_counts[cls] = len(imgs)
        total += len(imgs)

        bad = []
        for img_path in imgs:
            try:
                from PIL import Image
                with Image.open(img_path) as im:
                    im.verify()  # catches truncated files
            except Exception as e:
                bad.append((str(img_path), str(e)))
        corrupt_files.extend(bad)

        warn = " ⚠ TOO FEW" if len(imgs) < MIN_IMAGES_WARN else ""
        print(f"  {cls:<50} {len(imgs):>5} images{warn}")

    print(f"\nTotal images : {total}")
    print(f"Corrupt files: {len(corrupt_files)}")
    if corrupt_files:
        print("\nCorrupt file list:")
        for path, err in corrupt_files:
            print(f"  {path}  ({err})")

    # Write a summary CSV alongside the data folder
    summary_csv = root.parent / f"{root.name}_dataset_summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "count"])
        for cls, cnt in class_counts.items():
            w.writerow([cls, cnt])
    print(f"\nSummary CSV  : {summary_csv}")

    return len(corrupt_files)


def main():
    ap = argparse.ArgumentParser(description="Pre-flight dataset check for vision training.")
    ap.add_argument("--data", required=True, help="Root folder with one sub-dir per class.")
    args = ap.parse_args()
    n_corrupt = check_dataset(args.data)
    sys.exit(1 if n_corrupt else 0)


if __name__ == "__main__":
    main()
