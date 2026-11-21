"""Temperature scaling calibration and Expected Calibration Error (ECE) analysis.

Applies post-hoc temperature scaling to calibrate model confidence probabilities:
  z_scaled = z / T
where T > 0 is learned by minimizing Negative Log-Likelihood (NLL) on the validation set.

Computes:
  - ECE before and after calibration
  - Reliability diagrams (accuracy vs confidence across bins)
  - Optimal temperature T saved to config/calibration.toml
  - Calibration metrics saved to results/<name>/calibration_metrics.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.optimize import minimize_scalar

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_image(image_path: Path) -> np.ndarray:
    img = Image.open(image_path).convert("RGB")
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


def softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = x / max(temperature, 1e-4)
    e = np.exp(scaled - np.max(scaled, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> Tuple[float, List[Dict]]:
    """Compute Expected Calibration Error (ECE) and per-bin statistics."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(float)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0
    bin_stats = []

    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = float(np.mean(in_bin))

        if prop_in_bin > 0:
            accuracy_in_bin = float(np.mean(accuracies[in_bin]))
            avg_confidence_in_bin = float(np.mean(confidences[in_bin]))
            diff = abs(avg_confidence_in_bin - accuracy_in_bin)
            ece += diff * prop_in_bin
            bin_stats.append({
                "bin_lower": float(bin_lower),
                "bin_upper": float(bin_upper),
                "count": int(np.sum(in_bin)),
                "prop": prop_in_bin,
                "accuracy": accuracy_in_bin,
                "confidence": avg_confidence_in_bin,
                "gap": diff,
            })
        else:
            bin_stats.append({
                "bin_lower": float(bin_lower),
                "bin_upper": float(bin_upper),
                "count": 0,
                "prop": 0.0,
                "accuracy": 0.0,
                "confidence": 0.0,
                "gap": 0.0,
            })

    return float(ece), bin_stats


def compute_nll(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    """Compute cross-entropy / negative log likelihood under given temperature."""
    probs = softmax(logits, temperature)
    eps = 1e-12
    n = len(labels)
    log_probs = np.log(np.clip(probs[np.arange(n), labels], eps, 1.0))
    return float(-np.mean(log_probs))


def optimize_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Find scalar temperature T > 0 that minimizes NLL on validation logits."""
    def objective(t):
        return compute_nll(logits, labels, temperature=t)

    res = minimize_scalar(objective, bounds=(0.05, 10.0), method="bounded")
    return float(res.x)


def plot_reliability_diagram(
    bins_before: List[Dict],
    ece_before: float,
    bins_after: List[Dict],
    ece_after: float,
    temp: float,
    save_path: Path,
):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, bins, ece, title in zip(
        axes,
        [bins_before, bins_after],
        [ece_before, ece_after],
        [f"Uncalibrated (T=1.00, ECE={ece_before:.4f})", f"Temperature Scaled (T={temp:.3f}, ECE={ece_after:.4f})"],
    ):
        confs = [b["confidence"] for b in bins if b["count"] > 0]
        accs = [b["accuracy"] for b in bins if b["count"] > 0]
        counts = [b["count"] for b in bins if b["count"] > 0]

        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")
        if confs:
            ax.bar(
                confs,
                accs,
                width=0.06,
                alpha=0.6,
                color="skyblue",
                edgecolor="navy",
                label="Outputs",
            )
            # Gap bars
            gaps = [abs(c - a) for c, a in zip(confs, accs)]
            ax.bar(
                confs,
                gaps,
                bottom=[min(c, a) for c, a in zip(confs, accs)],
                width=0.06,
                alpha=0.3,
                color="red",
                edgecolor="crimson",
                hatch="//",
                label="Calibration Gap",
            )

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Accuracy")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.legend(loc="upper left")
        ax.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def update_calibration_toml(toml_path: Path, experiment_name: str, calib_dict: Dict):
    """Write or update section in config/calibration.toml."""
    toml_path.parent.mkdir(parents=True, exist_ok=True)
    existing_text = ""
    if toml_path.exists():
        existing_text = toml_path.read_text(encoding="utf-8")

    section_header = f"[{experiment_name}]"
    section_body = (
        f"{section_header}\n"
        f"temperature = {calib_dict['temperature']:.4f}\n"
        f"ece_before = {calib_dict['ece_before']:.4f}\n"
        f"ece_after = {calib_dict['ece_after']:.4f}\n"
        f"nll_before = {calib_dict['nll_before']:.4f}\n"
        f"nll_after = {calib_dict['nll_after']:.4f}\n"
    )

    if section_header in existing_text:
        # Replace existing section
        import re
        pattern = re.compile(rf"\[{re.escape(experiment_name)}\][^\[]*", re.MULTILINE)
        new_text = pattern.sub(section_body, existing_text)
    else:
        new_text = existing_text.rstrip() + "\n\n" + section_body if existing_text.strip() else section_body

    toml_path.write_text(new_text.strip() + "\n", encoding="utf-8")


def run_calibration(
    model_path: Path,
    classes_path: Path,
    val_dir: Path,
    out_dir: Path,
    experiment_name: str,
    calib_toml_path: Path = Path("config/calibration.toml"),
    max_samples: int = 1500,
) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(classes_path, "r") as f:
        class_names: List[str] = json.load(f)
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    # Collect validation samples
    samples: List[Tuple[Path, int]] = []
    for cls_name, cls_idx in class_to_idx.items():
        cls_folder = val_dir / cls_name
        if not cls_folder.is_dir():
            for sub in val_dir.iterdir():
                if sub.is_dir() and (sub.name in cls_name or cls_name.replace("Tomato___", "") in sub.name):
                    cls_folder = sub
                    break
        if not cls_folder.is_dir():
            continue
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
            for p in cls_folder.glob(ext):
                samples.append((p, cls_idx))

    if not samples:
        raise ValueError(f"No validation samples found in {val_dir} for classes {class_names}")

    # Subsample if large validation split to keep calibration fast
    if len(samples) > max_samples:
        rng = np.random.default_rng(42)
        idx_choice = rng.choice(len(samples), size=max_samples, replace=False)
        samples = [samples[i] for i in idx_choice]

    print(f"Calibrating on {len(samples)} validation images across {len(class_names)} classes.")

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

    # Model inference
    is_onnx = model_path.suffix.lower() == ".onnx"
    logits_list = []
    labels_list = []

    if is_onnx:
        import onnxruntime as ort
        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
        for p, y in samples:
            arr = preprocess_image(p)
            out = session.run([output_name], {input_name: arr})[0]
            logits_list.append(out[0])
            labels_list.append(y)
    else:
        import torch
        import torchvision.models as models
        torch_model = models.mobilenet_v3_small(weights=None)
        in_features = torch_model.classifier[3].in_features
        torch_model.classifier[3] = torch.nn.Linear(in_features, len(class_names))
        state = torch.load(model_path, map_location=torch.device("cpu"))
        torch_model.load_state_dict(state)
        torch_model.eval()
        with torch.no_grad():
            for p, y in samples:
                arr = preprocess_image(p)
                out = torch_model(torch.from_numpy(arr)).numpy()
                logits_list.append(out[0])
                labels_list.append(y)

    logits = np.array(logits_list)
    labels = np.array(labels_list)

    # Metrics before calibration (T=1.0)
    probs_uncal = softmax(logits, temperature=1.0)
    ece_before, bins_before = compute_ece(probs_uncal, labels)
    nll_before = compute_nll(logits, labels, temperature=1.0)

    # Learn optimal temperature
    optimal_T = optimize_temperature(logits, labels)

    # Metrics after calibration
    probs_cal = softmax(logits, temperature=optimal_T)
    ece_after, bins_after = compute_ece(probs_cal, labels)
    nll_after = compute_nll(logits, labels, temperature=optimal_T)

    # Reliability diagram
    diagram_path = out_dir / "calibration_reliability.png"
    plot_reliability_diagram(
        bins_before=bins_before,
        ece_before=ece_before,
        bins_after=bins_after,
        ece_after=ece_after,
        temp=optimal_T,
        save_path=diagram_path,
    )

    calib_results = {
        "experiment": experiment_name,
        "temperature": optimal_T,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "nll_before": nll_before,
        "nll_after": nll_after,
        "ece_reduction_pct": float((ece_before - ece_after) / max(ece_before, 1e-6) * 100.0),
        "validation_samples": len(samples),
        "bins_before": bins_before,
        "bins_after": bins_after,
    }

    # Save metrics JSON
    with open(out_dir / "calibration_metrics.json", "w") as f:
        json.dump(calib_results, f, indent=2)

    # Save to config/calibration.toml
    update_calibration_toml(calib_toml_path, experiment_name, calib_results)

    print("\n" + "=" * 60)
    print(f"CALIBRATION COMPLETE: {experiment_name}")
    print("=" * 60)
    print(f"ECE before:          {ece_before:.4f} (NLL: {nll_before:.4f})")
    print(f"Optimal Temperature: {optimal_T:.4f}")
    print(f"ECE after:           {ece_after:.4f} (NLL: {nll_after:.4f})")
    print(f"ECE Improvement:     {calib_results['ece_reduction_pct']:.2f}%")
    print(f"Diagram saved to:    {diagram_path}")
    print(f"Saved to:            {calib_toml_path}")
    print("=" * 60 + "\n")

    return calib_results


def main():
    parser = argparse.ArgumentParser(description="Calibrate model confidence with temperature scaling.")
    parser.add_argument("--name", type=str, default="vision", help="Experiment name")
    parser.add_argument("--model", type=Path, default=Path("results/vision/vision.onnx"), help="Model path")
    parser.add_argument("--classes", type=Path, default=Path("results/vision/class_names.json"), help="Classes json")
    parser.add_argument("--val-dir", type=Path, required=True, help="Validation dataset path")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory")
    parser.add_argument("--calib-toml", type=Path, default=Path("config/calibration.toml"), help="calibration.toml path")
    parser.add_argument("--max-samples", type=int, default=1500, help="Max val samples to evaluate")
    args = parser.parse_args()

    out_dir = args.out_dir or Path(f"results/{args.name}")
    run_calibration(
        model_path=args.model,
        classes_path=args.classes,
        val_dir=args.val_dir,
        out_dir=out_dir,
        experiment_name=args.name,
        calib_toml_path=args.calib_toml,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
