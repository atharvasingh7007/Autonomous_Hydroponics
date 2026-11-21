"""Classic-CV plant metrics (no deep learning): green canopy ratio and yellowing ratio.

Used for tracking growth rate and providing extra features for the decision model.

CLI Usage:
  python canopy.py <image_folder> [--out output.csv]

Filename Format:
  Every image file in the target folder must contain a valid timestamp in one of:
    - YYYYMMDD_HHMMSS   (e.g., '20261028_123000.jpg', 'img_20261028_123000.png')
    - YYYY-MM-DD_HH-MM-SS (e.g., '2026-10-28_12-30-00.jpg')
    - YYYY-MM-DDTHH-MM-SS (e.g., '2026-10-28T12-30-00.jpg')
  If any image does not conform to the timestamp format, processing halts
  immediately with a clear ValueError.
"""
import argparse
import csv
import io
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union
import numpy as np
from PIL import Image

TIMESTAMP_PATTERNS = [
    # YYYY-MM-DD_HH-MM-SS or YYYY-MM-DDTHH-MM-SS
    (re.compile(r"(\d{4})-(\d{2})-(\d{2})[T_](\d{2})-(\d{2})-(\d{2})"), "%Y-%m-%d %H:%M:%S"),
    # YYYYMMDD_HHMMSS
    (re.compile(r"(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})"), "%Y-%m-%d %H:%M:%S"),
    # YYYY-MM-DD_HHMMSS
    (re.compile(r"(\d{4})-(\d{2})-(\d{2})_(\d{2})(\d{2})(\d{2})"), "%Y-%m-%d %H:%M:%S"),
]

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_timestamp_from_filename(filename: str) -> str:
    """Extract and validate ISO timestamp from filename.

    Raises ValueError if filename does not contain a recognizable timestamp pattern.
    """
    stem = Path(filename).stem
    for pattern, _ in TIMESTAMP_PATTERNS:
        m = pattern.search(stem)
        if m:
            y, mo, d, h, mi, s = map(int, m.groups())
            try:
                dt = datetime(y, mo, d, h, mi, s)
                return dt.strftime("%Y-%m-%d %H:%M:%S")
            except ValueError as e:
                raise ValueError(f"Invalid date/time values in filename '{filename}': {e}") from e

    raise ValueError(
        f"Filename '{filename}' does not match expected timestamp format. "
        "Expected patterns: 'YYYYMMDD_HHMMSS' (e.g. 20261028_120000.jpg) or "
        "'YYYY-MM-DD_HH-MM-SS' (e.g. 2026-10-28_12-00-00.jpg)."
    )


def canopy_metrics(path_or_img: Union[str, Path, Image.Image]) -> Dict[str, float]:
    """Compute canopy_ratio, green_ratio, and yellow_share from image or path.

    Returns:
        Dict with keys:
          - canopy_ratio: fraction of pixels identified as plant (green | yellow)
          - green_ratio: fraction of pixels identified as healthy green
          - yellow_share: fraction of plant canopy that is yellowing (0.0 if no plant)
    """
    if isinstance(path_or_img, (str, Path)):
        p = Path(path_or_img)
        if not p.exists() or p.stat().st_size == 0:
            return {"canopy_ratio": 0.0, "green_ratio": 0.0, "yellow_share": 0.0}
        img = Image.open(p)
    else:
        img = path_or_img

    if img.size[0] == 0 or img.size[1] == 0:
        return {"canopy_ratio": 0.0, "green_ratio": 0.0, "yellow_share": 0.0}

    # Resize to standard analysis resolution (320x240)
    resized = img.convert("RGB").resize((320, 240))
    hsv = np.asarray(resized.convert("HSV")).astype(np.float32)
    h, s, v = hsv[..., 0] * 360 / 255.0, hsv[..., 1] / 255.0, hsv[..., 2] / 255.0

    green = (h >= 70) & (h <= 160) & (s > 0.25) & (v > 0.2)
    yellow = (h >= 38) & (h < 70) & (s > 0.35) & (v > 0.35)
    plant = green | yellow
    n = float(h.size)

    plant_count = float(plant.sum())
    green_count = float(green.sum())
    yellow_count = float(yellow.sum())

    canopy_ratio = plant_count / n
    green_ratio = green_count / n
    yellow_share = yellow_count / plant_count if plant_count > 0 else 0.0

    return {
        "canopy_ratio": float(canopy_ratio),
        "green_ratio": float(green_ratio),
        "yellow_share": float(yellow_share),
    }


def canopy_ratio_to_cm2(canopy_ratio: float, tower_footprint_cm2: float = 8000.0) -> float:
    """Convert canopy pixel ratio [0.0, 1.0] to physical canopy surface area in cm^2.

    tower_footprint_cm2 is the physical field-of-view area covered by the tower camera
    (default: 8000.0 cm^2 matching spec §9 and decision/sim_data.py expected range).
    """
    return float(max(0.0, float(canopy_ratio) * tower_footprint_cm2))


def process_folder(folder_path: Union[str, Path], output_csv: Optional[Union[str, Path]] = None) -> List[Dict[str, Union[str, float]]]:
    """Process all images in folder, validate timestamps, and return/write CSV records."""
    folder = Path(folder_path)
    if not folder.is_dir():
        raise FileNotFoundError(f"Directory not found: {folder_path}")

    files = sorted([f for f in folder.iterdir() if f.suffix.lower() in VALID_EXTENSIONS])
    records = []

    for f in files:
        ts = parse_timestamp_from_filename(f.name)
        m = canopy_metrics(f)
        records.append({
            "timestamp": ts,
            "filename": f.name,
            "canopy_ratio": round(m["canopy_ratio"], 4),
            "green_ratio": round(m["green_ratio"], 4),
            "yellow_share": round(m["yellow_share"], 4),
        })

    # Sort records chronologically
    records.sort(key=lambda r: r["timestamp"])

    fieldnames = ["timestamp", "filename", "canopy_ratio", "green_ratio", "yellow_share"]

    if output_csv:
        out_p = Path(output_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)
    else:
        writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    return records


def main():
    parser = argparse.ArgumentParser(description="Compute canopy metrics for all timestamped images in a folder.")
    parser.add_argument("folder", help="Path to folder containing timestamped images")
    parser.add_argument("--out", "-o", help="Optional output CSV path (defaults to stdout)", default=None)
    args = parser.parse_args()

    try:
        recs = process_folder(args.folder, args.out)
        if args.out:
            print(f"Processed {len(recs)} images -> {args.out}")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
