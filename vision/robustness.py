"""Robustness evaluation for tomato leaf vision models under realistic capture corruptions.

Evaluates test-split accuracy and macro-F1 under:
  1. Clean baseline (unperturbed)
  2. Brightness +30% (bright greenhouse sunlight)
  3. Brightness -30% (underexposed canopy shadow)
  4. Gaussian Blur (camera defocus / motion blur)
  5. JPEG Compression (quality=30, low-bandwidth edge transmission)
  6. Field Zoom/Crop (central 70% crop simulating variable camera distance)

Saves:
  - results/<name>/robustness_metrics.json
  - results/<name>/robustness_chart.png
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import classification_report

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# --- Corruption Transforms ---

def corrupt_brightness_high(img: Image.Image) -> Image.Image:
    """Increase brightness by +30%."""
    enhancer = ImageEnhance.Brightness(img)
    return enhancer.enhance(1.3)


def corrupt_brightness_low(img: Image.Image) -> Image.Image:
    """Decrease brightness by -30%."""
    enhancer = ImageEnhance.Brightness(img)
    return enhancer.enhance(0.7)


def corrupt_gaussian_blur(img: Image.Image) -> Image.Image:
    """Apply Gaussian blur radius 2.0."""
    return img.filter(ImageFilter.GaussianBlur(radius=2.0))


def corrupt_jpeg_compression(img: Image.Image) -> Image.Image:
    """Simulate severe JPEG compression artifacts (quality=30)."""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=30)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def corrupt_center_crop(img: Image.Image) -> Image.Image:
    """Crop central 70% and resize back to original size."""
    w, h = img.size
    crop_w, crop_h = int(w * 0.70), int(h * 0.70)
    left = (w - crop_w) // 2
    top = (h - crop_h) // 2
    cropped = img.crop((left, top, left + crop_w, top + crop_h))
    return cropped.resize((w, h), Image.BILINEAR)


CORRUPTIONS: Dict[str, Callable[[Image.Image], Image.Image]] = {
    "clean": lambda img: img,
    "brightness_high_+30%": corrupt_brightness_high,
    "brightness_low_-30%": corrupt_brightness_low,
    "gaussian_blur": corrupt_gaussian_blur,
    "jpeg_quality_30": corrupt_jpeg_compression,
    "field_crop_70%": corrupt_center_crop,
}


def preprocess_pil(img: Image.Image) -> np.ndarray:
    w, h = img.size
    if w < h:
        new_w, new_h = 256, int(256 * h / w)
    else:
        new_w, new_h = int(256 * w / h), 256
    img = img.resize((new_w, new_h), Image.BILINEAR)

    left = (new_w - 224) // 2
    top = (new_h - 224) // 2
    img = img.crop((left, top, left + 224, top + 224))

    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    arr = arr.transpose(2, 0, 1)[np.newaxis, ...]
    return arr


def run_robustness(
    model_path: Path,
    classes_path: Path,
    test_dir: Path,
    out_dir: Path,
    experiment_name: str,
    max_samples: int = 600,
) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(classes_path, "r") as f:
        class_names: List[str] = json.load(f)
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    # Collect test samples
    samples: List[Tuple[Path, int]] = []
    for cls_name, cls_idx in class_to_idx.items():
        cls_folder = test_dir / cls_name
        if not cls_folder.is_dir():
            for sub in test_dir.iterdir():
                if sub.is_dir() and (sub.name in cls_name or cls_name.replace("Tomato___", "") in sub.name):
                    cls_folder = sub
                    break
        if not cls_folder.is_dir():
            continue
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
            for p in cls_folder.glob(ext):
                samples.append((p, cls_idx))

    if not samples:
        raise ValueError(f"No test samples found in {test_dir} for classes {class_names}")

    if len(samples) > max_samples:
        rng = np.random.default_rng(42)
        idx_choice = rng.choice(len(samples), size=max_samples, replace=False)
        samples = [samples[i] for i in idx_choice]

    print(f"Running robustness test on {len(samples)} images for experiment: {experiment_name}")

    # Fallback to .pt if .onnx not found or vice versa
    if not model_path.exists():
        for candidate in [
            model_path.with_suffix(".pt"),
            model_path.parent / "vision_best.pt",
            model_path.parent / f"{experiment_name}_best.pt",
            model_path.parent / "model.onnx",
        ]:
            if candidate.exists():
                print(f"Notice: {model_path} not found, falling back to {candidate}")
                model_path = candidate
                break

    # Initialize model session
    is_onnx = model_path.suffix.lower() == ".onnx"
    session = None
    torch_model = None

    if is_onnx:
        import onnxruntime as ort
        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
    else:
        import torch
        import torchvision.models as models
        torch_model = models.mobilenet_v3_small(weights=None)
        in_features = torch_model.classifier[3].in_features
        torch_model.classifier[3] = torch.nn.Linear(in_features, len(class_names))
        state = torch.load(model_path, map_location=torch.device("cpu"))
        torch_model.load_state_dict(state)
        torch_model.eval()

    def predict(arr: np.ndarray) -> int:
        if is_onnx:
            out = session.run([output_name], {input_name: arr})[0]
            return int(np.argmax(out[0]))
        else:
            with torch.no_grad():
                out = torch_model(torch.from_numpy(arr)).numpy()
            return int(np.argmax(out[0]))

    results = {}
    clean_f1 = None
    clean_acc = None

    for corruption_name, corrupt_fn in CORRUPTIONS.items():
        y_true = []
        y_pred = []

        for img_path, label in samples:
            raw_img = Image.open(img_path).convert("RGB")
            c_img = corrupt_fn(raw_img)
            arr = preprocess_pil(c_img)
            pred = predict(arr)

            y_true.append(label)
            y_pred.append(pred)

        acc = float(np.mean(np.array(y_true) == np.array(y_pred)))
        report = classification_report(
            y_true,
            y_pred,
            labels=list(range(len(class_names))),
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )
        macro_f1 = float(report["macro avg"]["f1-score"])

        if corruption_name == "clean":
            clean_acc = acc
            clean_f1 = macro_f1
            acc_drop = 0.0
            f1_drop = 0.0
        else:
            acc_drop = float((clean_acc - acc) / max(clean_acc, 1e-6) * 100.0)
            f1_drop = float((clean_f1 - macro_f1) / max(clean_f1, 1e-6) * 100.0)

        results[corruption_name] = {
            "accuracy": acc,
            "macro_f1": macro_f1,
            "accuracy_drop_pct": acc_drop,
            "macro_f1_drop_pct": f1_drop,
        }
        print(f"[{corruption_name:22s}] Acc: {acc*100:5.2f}% | Macro-F1: {macro_f1*100:5.2f}% | F1 Drop: {f1_drop:5.2f}%")

    out_json = {
        "experiment": experiment_name,
        "test_samples": len(samples),
        "corruptions": results,
    }

    # Save JSON
    metrics_path = out_dir / "robustness_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(out_json, f, indent=2)

    # Plot Chart
    c_names = list(results.keys())
    f1_vals = [results[k]["macro_f1"] * 100 for k in c_names]
    colors = ["#2ecc71" if k == "clean" else "#e74c3c" if results[k]["macro_f1_drop_pct"] > 15 else "#f39c12" for k in c_names]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(c_names, f1_vals, color=colors, edgecolor="black", alpha=0.85)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Macro-F1 (%)", fontsize=11, fontweight="bold")
    ax.set_title(f"Model Robustness Under Field Corruptions ({experiment_name})", fontsize=12, fontweight="bold")
    ax.axvline(f1_vals[0], color="green", linestyle="--", alpha=0.7, label=f"Clean Baseline ({f1_vals[0]:.1f}%)")
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 1.0, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=9)
    ax.legend(loc="lower right")
    ax.grid(True, linestyle=":", alpha=0.6, axis="x")
    fig.tight_layout()

    chart_path = out_dir / "robustness_chart.png"
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)

    print(f"\nRobustness metrics saved to: {metrics_path}")
    print(f"Robustness chart saved to:   {chart_path}\n")

    return out_json


def main():
    parser = argparse.ArgumentParser(description="Evaluate vision model robustness under visual corruptions.")
    parser.add_argument("--name", type=str, default="vision", help="Experiment name")
    parser.add_argument("--model", type=Path, default=Path("results/vision/vision.onnx"), help="Model path")
    parser.add_argument("--classes", type=Path, default=Path("results/vision/class_names.json"), help="Classes json")
    parser.add_argument("--test-dir", type=Path, required=True, help="Test dataset path")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory")
    parser.add_argument("--max-samples", type=int, default=600, help="Max test samples")
    args = parser.parse_args()

    out_dir = args.out_dir or Path(f"results/{args.name}")
    run_robustness(
        model_path=args.model,
        classes_path=args.classes,
        test_dir=args.test_dir,
        out_dir=out_dir,
        experiment_name=args.name,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
