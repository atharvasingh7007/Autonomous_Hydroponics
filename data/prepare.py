"""data/prepare.py — Common taxonomy preparation and stratified dataset splitting.

Prepares two ImageFolder views:
  1. mendeley7 (Mendeley-only, 7 classes)
  2. unified12 (PlantVillage + Mendeley union, 12 classes with source tagging)

Features:
  - Fixed-seed stratified 70/15/15 split.
  - SHA-256 hashing to guarantee exact duplicates never cross splits.
  - Source tagging per image filename (pv_*, mendeley_*).
  - Corrupt image detection using Pillow.
  - Manifest generation and leakage risk analysis.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tomllib
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
CONFIG_PATH = REPO_ROOT / "config" / "class_map.toml"
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def compute_sha256(filepath: Path) -> str:
    """Compute SHA-256 digest of a file in chunks."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def verify_image(filepath: Path) -> bool:
    """Verify that an image is readable by Pillow."""
    try:
        with Image.open(filepath) as im:
            im.verify()
        return True
    except Exception:
        return False


def load_class_map(config_path: Path) -> dict:
    """Load taxonomy and mappings from config/class_map.toml."""
    with open(config_path, "rb") as f:
        return tomllib.load(f)


def link_or_copy(src: Path, dst: Path, mode: str = "auto") -> str:
    """Place file in view using hardlink, symlink, or copy."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return "exists"

    if mode == "auto":
        mode = "hardlink" if sys.platform.startswith("win") else "symlink"

    if mode == "hardlink":
        try:
            os.link(src, dst)
            return "hardlink"
        except Exception:
            shutil.copy2(src, dst)
            return "copy"
    elif mode == "symlink":
        try:
            os.symlink(src, dst)
            return "symlink"
        except Exception:
            shutil.copy2(src, dst)
            return "copy"
    else:
        shutil.copy2(src, dst)
        return "copy"


def scan_dataset(
    source_key: str,
    raw_dir: Path,
    mapping: Dict[str, str],
) -> Tuple[List[dict], List[str]]:
    """Scan raw dataset folder, map to canonical classes, compute hashes."""
    samples = []
    corrupt = []

    if not raw_dir.is_dir():
        print(f"Warning: Raw dataset directory not found: {raw_dir}")
        return samples, corrupt

    for folder_name, canonical_class in mapping.items():
        folder_path = raw_dir / folder_name
        if not folder_path.is_dir():
            continue

        for f in folder_path.iterdir():
            if not f.is_file() or f.suffix.lower() not in VALID_EXTENSIONS:
                continue
            if f.stat().st_size == 0:
                corrupt.append(str(f))
                continue

            if not verify_image(f):
                corrupt.append(str(f))
                continue

            digest = compute_sha256(f)
            samples.append({
                "source": source_key,
                "raw_folder": folder_name,
                "class": canonical_class,
                "original_path": str(f.resolve()),
                "filename": f.name,
                "sha256": digest,
            })

    return samples, corrupt


def split_grouped_samples(
    samples: List[dict],
    seed: int = 42,
    train_r: float = 0.70,
    val_r: float = 0.15,
    test_r: float = 0.15,
) -> Dict[str, List[dict]]:
    """Perform stratified split where duplicate SHA-256 hashes are kept together."""
    rng = np.random.default_rng(seed)

    # 1. Group by SHA-256 hash to prevent exact duplicate leakage across splits
    hash_to_samples = defaultdict(list)
    for s in samples:
        hash_to_samples[s["sha256"]].append(s)

    # 2. Form unique groups with stratification key (class, source)
    group_keys = list(hash_to_samples.keys())
    # Identify stratum for each hash group based on its first instance
    strata = defaultdict(list)
    for h in group_keys:
        primary = hash_to_samples[h][0]
        stratum_key = (primary["class"], primary["source"])
        strata[stratum_key].append(h)

    splits = {"train": [], "val": [], "test": []}

    # 3. Stratified split for each stratum
    for stratum_key, hashes in strata.items():
        shuffled = np.array(hashes)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(np.round(n * train_r))
        n_val = int(np.round(n * val_r))
        # Ensure at least 1 in val and test if n >= 3
        if n >= 3:
            n_train = max(1, min(n - 2, n_train))
            n_val = max(1, min(n - n_train - 1, n_val))

        train_hashes = set(shuffled[:n_train])
        val_hashes = set(shuffled[n_train : n_train + n_val])
        test_hashes = set(shuffled[n_train + n_val :])

        for h in train_hashes:
            for s in hash_to_samples[h]:
                s_copy = dict(s)
                s_copy["split"] = "train"
                splits["train"].append(s_copy)

        for h in val_hashes:
            for s in hash_to_samples[h]:
                s_copy = dict(s)
                s_copy["split"] = "val"
                splits["val"].append(s_copy)

        for h in test_hashes:
            for s in hash_to_samples[h]:
                s_copy = dict(s)
                s_copy["split"] = "test"
                splits["test"].append(s_copy)

    return splits


def build_imagefolder_view(
    splits: Dict[str, List[dict]],
    target_dir: Path,
    link_mode: str = "auto",
) -> List[dict]:
    """Create directory structure target_dir/<split>/<class>/<tagged_filename>."""
    manifest = []
    for split_name, sample_list in splits.items():
        for s in sample_list:
            cls = s["class"]
            src_tag = "mendeley" if s["source"] == "mendeley" else "pv"
            short_h = s["sha256"][:8]
            safe_name = f"{src_tag}_{short_h}_{s['filename']}"
            dst_path = target_dir / split_name / cls / safe_name

            link_or_copy(Path(s["original_path"]), dst_path, mode=link_mode)

            record = dict(s)
            record["view_path"] = str(dst_path.relative_to(REPO_ROOT) if dst_path.is_relative_to(REPO_ROOT) else dst_path)
            record["split"] = split_name
            manifest.append(record)

    return manifest


def main():
    parser = argparse.ArgumentParser(description="Prepare common taxonomy and stratified dataset views.")
    parser.add_argument("--config", default=str(CONFIG_PATH), help="Path to config/class_map.toml")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "data"), help="Output directory for data views")
    parser.add_argument("--seed", type=int, default=42, help="Fixed random seed for split")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--link-mode", choices=["auto", "hardlink", "symlink", "copy"], default="auto")
    args = parser.parse_args()

    cfg = load_class_map(Path(args.config))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("========================================================================")
    print(" HYDROPONICS AI — DATASET PREPARATION & TAXONOMY SPLITTER")
    print(f" Taxonomy Config : {args.config}")
    print(f" Output View Dir : {out_dir}")
    print(f" Split Ratio     : {args.train_ratio:.2f} train / {args.val_ratio:.2f} val / {args.test_ratio:.2f} test (Seed: {args.seed})")
    print("========================================================================")

    # 1. Scan sources
    all_corrupt = {}
    sources_data = {}
    for s_key, s_info in cfg["sources"].items():
        raw_p = REPO_ROOT / s_info["raw_folder"]
        print(f"\nScanning source: {s_info['name']} ({raw_p})...")
        samples, corrupt = scan_dataset(s_key, raw_p, s_info["mapping"])
        sources_data[s_key] = samples
        all_corrupt[s_key] = corrupt
        print(f"  Valid samples: {len(samples)} | Corrupt files: {len(corrupt)}")

    # 2. Counts per class per source
    counts_table = defaultdict(lambda: defaultdict(int))
    for s_key, samples in sources_data.items():
        for s in samples:
            counts_table[s["class"]][s_key] += 1

    print("\n--- Class Counts by Source ---")
    header = f"{'Canonical Class':<25} {'PlantVillage':>15} {'Mendeley':>15} {'Total':>12}"
    print(header)
    print("-" * len(header))
    for cls in cfg["taxonomy"]["unified12_classes"]:
        pv_c = counts_table[cls]["plantvillage"]
        men_c = counts_table[cls]["mendeley"]
        tot = pv_c + men_c
        print(f"{cls:<25} {pv_c:>15} {men_c:>15} {tot:>12}")

    # 3. Check exact duplicates
    all_samples = sources_data["plantvillage"] + sources_data["mendeley"]
    seen_hashes = set()
    dup_count = 0
    for s in all_samples:
        if s["sha256"] in seen_hashes:
            dup_count += 1
        seen_hashes.add(s["sha256"])
    print(f"\nExact duplicate images identified: {dup_count} (hashed together to prevent cross-split leakage)")

    # 4. Prepare Mendeley7 view
    print("\n--- Generating ImageFolder view: mendeley7 ---")
    mendeley_samples = sources_data.get("mendeley", [])
    mendeley_splits = split_grouped_samples(
        mendeley_samples,
        seed=args.seed,
        train_r=args.train_ratio,
        val_r=args.val_ratio,
        test_r=args.test_ratio,
    )
    mendeley_dir = out_dir / "mendeley7"
    mendeley_manifest = build_imagefolder_view(mendeley_splits, mendeley_dir, link_mode=args.link_mode)
    print(f"  mendeley7: {len(mendeley_splits['train'])} train, {len(mendeley_splits['val'])} val, {len(mendeley_splits['test'])} test")

    # 5. Prepare Unified12 view
    print("\n--- Generating ImageFolder view: unified12 ---")
    unified_splits = split_grouped_samples(
        all_samples,
        seed=args.seed,
        train_r=args.train_ratio,
        val_r=args.val_ratio,
        test_r=args.test_ratio,
    )
    unified_dir = out_dir / "unified12"
    unified_manifest = build_imagefolder_view(unified_splits, unified_dir, link_mode=args.link_mode)
    print(f"  unified12: {len(unified_splits['train'])} train, {len(unified_splits['val'])} val, {len(unified_splits['test'])} test")

    # 6. Leakage risk assessment statement
    leakage_statement = (
        "LEAKAGE RISK DISCLOSURE: PlantVillage and Mendeley datasets contain multiple photographs "
        "taken of the identical physical leaf or plant under fixed studio conditions. Because neither "
        "dataset provides individual plant IDs or timestamps, standard stratified splitting by image "
        "cannot prevent frames of the same physical plant from being present in both train and validation "
        "splits. While SHA-256 deduplication guarantees identical image files never cross splits, the "
        "resulting validation and test metrics represent an upper bound rather than true field generalization."
    )

    # 7. Save dataset summary and manifests
    summary = {
        "seed": args.seed,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "class_counts": {
            cls: {
                "plantvillage": counts_table[cls]["plantvillage"],
                "mendeley": counts_table[cls]["mendeley"],
                "total": counts_table[cls]["plantvillage"] + counts_table[cls]["mendeley"],
            }
            for cls in cfg["taxonomy"]["unified12_classes"]
        },
        "corrupt_files": all_corrupt,
        "exact_duplicates_count": dup_count,
        "leakage_risk_analysis": leakage_statement,
        "mendeley7_counts": {k: len(v) for k, v in mendeley_splits.items()},
        "unified12_counts": {k: len(v) for k, v in unified_splits.items()},
    }

    summary_file = out_dir / "dataset_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(out_dir / "mendeley7_manifest.json", "w", encoding="utf-8") as f:
        json.dump(mendeley_manifest, f, indent=2)

    with open(out_dir / "unified12_manifest.json", "w", encoding="utf-8") as f:
        json.dump(unified_manifest, f, indent=2)

    print("\n========================================================================")
    print(f" [OK] Summary saved     : {summary_file}")
    print(f" [OK] Mendeley7 View    : {mendeley_dir}")
    print(f" [OK] Unified12 View    : {unified_dir}")
    print(f" [INFO] Leakage Note    : {leakage_statement[:90]}...")
    print("========================================================================\n")


if __name__ == "__main__":
    main()
