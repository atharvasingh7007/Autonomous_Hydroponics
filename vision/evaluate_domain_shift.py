"""Evaluate the PlantVillage vision model on Mendeley test images under domain shift.

Task:
  Evaluate the 10-class PlantVillage-trained model on the Mendeley test set
  restricted to the 5 shared classes:
    - Bacterial_spot
    - Early_blight
    - Late_blight
    - Yellow_Leaf_Curl_Virus
    - healthy

Reports:
  - Accuracy and macro-F1 under domain shift
  - Per-class precision, recall, F1, and support
  - 5x5 confusion matrix plot
  - Gap vs PlantVillage same-source validation metrics
  - Full output written to results/exp2_domain_shift/
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

SHARED_CLASSES = [
    "Bacterial_spot",
    "Early_blight",
    "Late_blight",
    "Yellow_Leaf_Curl_Virus",
    "healthy",
]

PV_CLASS_MAPPING = {
    "Tomato___Bacterial_spot": "Bacterial_spot",
    "Tomato___Early_blight": "Early_blight",
    "Tomato___Late_blight": "Late_blight",
    "Tomato___Leaf_Mold": "Leaf_Mold",
    "Tomato___Septoria_leaf_spot": "Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Spider_mites",
    "Tomato___Target_Spot": "Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus": "Mosaic_virus",
    "Tomato___healthy": "healthy",
}


def preprocess_image(image_path: Path) -> np.ndarray:
    """Preprocess image matching training & infer_vision transform."""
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
    arr = arr.transpose(2, 0, 1)[np.newaxis, ...]  # (1, 3, 224, 224)
    return arr


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def plot_cm(cm: np.ndarray, labels: List[str], save_path: Path, title: str):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=labels,
        yticklabels=labels,
        title=title,
        ylabel="True Label (Mendeley)",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 1.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def run_evaluation(
    model_path: Path,
    classes_path: Path,
    mendeley_test_dir: Path,
    pv_metrics_path: Path,
    out_dir: Path,
) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(classes_path, "r") as f:
        pv_classes: List[str] = json.load(f)

    # Map pv class names to indices
    pv_name_to_idx = {name: i for i, name in enumerate(pv_classes)}
    # Find indices for the 5 shared classes
    shared_to_pv_idx = {}
    for pv_name, canonical in PV_CLASS_MAPPING.items():
        if canonical in SHARED_CLASSES and pv_name in pv_name_to_idx:
            shared_to_pv_idx[canonical] = pv_name_to_idx[pv_name]

    print(f"PV classes ({len(pv_classes)}): {pv_classes}")
    print(f"Shared class indices in PV model: {shared_to_pv_idx}")

    # Load model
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
        device = torch.device("cpu")
        torch_model = models.mobilenet_v3_small(weights=None)
        in_features = torch_model.classifier[3].in_features
        torch_model.classifier[3] = torch.nn.Linear(in_features, len(pv_classes))
        state = torch.load(model_path, map_location=device)
        torch_model.load_state_dict(state)
        torch_model.eval()

    # Collect test images for shared classes
    samples: List[Tuple[Path, str]] = []
    for cls_name in SHARED_CLASSES:
        cls_dir = mendeley_test_dir / cls_name
        if not cls_dir.is_dir():
            continue
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
            for p in cls_dir.glob(ext):
                samples.append((p, cls_name))

    print(f"Found {len(samples)} Mendeley test images across shared classes.")
    if not samples:
        raise ValueError(f"No test images found in {mendeley_test_dir} for shared classes: {SHARED_CLASSES}")

    # Inference loop
    y_true_canonical = []
    logits_all = []

    for img_path, true_cls in samples:
        arr = preprocess_image(img_path)
        if is_onnx:
            out = session.run([output_name], {input_name: arr})[0]  # shape (1, 10)
            logits = out[0]
        else:
            with torch.no_grad():
                tensor_in = torch.from_numpy(arr)
                out = torch_model(tensor_in).numpy()
            logits = out[0]

        logits_all.append(logits)
        y_true_canonical.append(true_cls)

    logits_all = np.array(logits_all)  # shape (N, 10)
    probs_all = softmax(logits_all)

    # 1. Restricted 5-class evaluation
    # Extract logits for shared classes only
    shared_eval_classes = [c for c in SHARED_CLASSES if c in shared_to_pv_idx]
    shared_eval_indices = [shared_to_pv_idx[c] for c in shared_eval_classes]

    shared_logits = logits_all[:, shared_eval_indices]
    shared_preds_idx = np.argmax(shared_logits, axis=1)
    y_pred_restricted = [shared_eval_classes[i] for i in shared_preds_idx]

    report_restricted = classification_report(
        y_true_canonical,
        y_pred_restricted,
        labels=shared_eval_classes,
        output_dict=True,
        zero_division=0,
    )
    acc_restricted = float(np.mean(np.array(y_true_canonical) == np.array(y_pred_restricted)))
    macro_f1_restricted = float(report_restricted["macro avg"]["f1-score"])

    # 2. Unconstrained 10-class evaluation
    unconstrained_preds_idx = np.argmax(logits_all, axis=1)
    unconstrained_preds_pv = [pv_classes[i] for i in unconstrained_preds_idx]
    unconstrained_preds_canonical = [
        PV_CLASS_MAPPING.get(name, name) for name in unconstrained_preds_pv
    ]

    unconstrained_matches = np.array(y_true_canonical) == np.array(unconstrained_preds_canonical)
    acc_unconstrained = float(np.mean(unconstrained_matches))

    # Confusion matrix (5x5 for restricted evaluation)
    cm = confusion_matrix(y_true_canonical, y_pred_restricted, labels=shared_eval_classes)
    cm_path = out_dir / "confusion_matrix.png"
    plot_cm(cm, shared_eval_classes, cm_path, "Domain Shift Confusion Matrix (Mendeley Test on PV Model)")

    # Read PlantVillage baseline metrics
    pv_baseline = {}
    gap_metrics = {}
    if pv_metrics_path.exists():
        with open(pv_metrics_path, "r") as f:
            pv_metrics = json.load(f)
        pv_val_acc = float(pv_metrics.get("val_accuracy", 0.0))
        pv_report = pv_metrics.get("val_report", {})

        # Compute PV validation macro-F1 on the shared classes
        shared_pv_f1s = []
        for pv_name, canonical in PV_CLASS_MAPPING.items():
            if canonical in shared_eval_classes and pv_name in pv_report:
                shared_pv_f1s.append(pv_report[pv_name]["f1-score"])

        pv_shared_macro_f1 = float(np.mean(shared_pv_f1s)) if shared_pv_f1s else float(pv_metrics.get("val_macro_f1", 0.0))

        pv_baseline = {
            "source": "PlantVillage same-source validation",
            "val_accuracy": pv_val_acc,
            "shared_classes_macro_f1": pv_shared_macro_f1,
            "per_class_f1": {
                canonical: pv_report.get(pv_name, {}).get("f1-score", 0.0)
                for pv_name, canonical in PV_CLASS_MAPPING.items()
                if canonical in shared_eval_classes
            },
        }

        gap_metrics = {
            "accuracy_drop_restricted": float(pv_val_acc - acc_restricted),
            "macro_f1_drop_restricted": float(pv_shared_macro_f1 - macro_f1_restricted),
            "accuracy_drop_unconstrained": float(pv_val_acc - acc_unconstrained),
        }

    # Summary dictionary
    results = {
        "experiment": "exp2_domain_shift",
        "model_path": str(model_path),
        "total_test_samples": len(samples),
        "shared_classes": shared_eval_classes,
        "restricted_5class": {
            "accuracy": acc_restricted,
            "macro_f1": macro_f1_restricted,
            "classification_report": report_restricted,
            "confusion_matrix": cm.tolist(),
        },
        "unconstrained_10class": {
            "accuracy": acc_unconstrained,
        },
        "plantvillage_baseline": pv_baseline,
        "domain_shift_gap": gap_metrics,
    }

    # Save metrics JSON
    metrics_path = out_dir / "exp2_domain_shift_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=2)

    # Save class_names.json (for shared classes evaluated)
    with open(out_dir / "class_names.json", "w") as f:
        json.dump(shared_eval_classes, f, indent=2)

    # Copy ONNX if available
    onnx_dest = out_dir / "vision.onnx"
    if model_path.suffix.lower() == ".onnx" and model_path.exists():
        shutil.copy2(model_path, onnx_dest)
    elif (model_path.parent / "vision.onnx").exists():
        shutil.copy2(model_path.parent / "vision.onnx", onnx_dest)

    print("\n" + "=" * 60)
    print("EXP2 DOMAIN SHIFT EVALUATION COMPLETE")
    print("=" * 60)
    print(f"Total Mendeley test samples evaluated: {len(samples)}")
    print(f"Restricted 5-class Accuracy:  {acc_restricted * 100:.2f}%")
    print(f"Restricted 5-class Macro-F1:  {macro_f1_restricted * 100:.2f}%")
    print(f"Unconstrained 10-class Acc:   {acc_unconstrained * 100:.2f}%")
    if pv_baseline:
        print(f"PlantVillage Val Baseline Acc: {pv_baseline['val_accuracy'] * 100:.2f}%")
        print(f"Accuracy Drop (Domain Gap):    {gap_metrics['accuracy_drop_restricted'] * 100:.2f}%")
        print(f"Macro-F1 Drop (Domain Gap):    {gap_metrics['macro_f1_drop_restricted'] * 100:.2f}%")
    print(f"Metrics saved to: {metrics_path}")
    print(f"Confusion matrix saved to: {cm_path}")
    print("=" * 60 + "\n")

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate domain shift on Mendeley test images.")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("results/vision/vision.onnx"),
        help="Path to PlantVillage ONNX or PT model",
    )
    parser.add_argument(
        "--classes",
        type=Path,
        default=Path("results/vision/class_names.json"),
        help="Path to PlantVillage class_names.json",
    )
    parser.add_argument(
        "--mendeley-test",
        type=Path,
        default=Path("data/mendeley7/test"),
        help="Path to Mendeley test folder",
    )
    parser.add_argument(
        "--pv-metrics",
        type=Path,
        default=Path("results/vision/vision_metrics.json"),
        help="Path to PlantVillage vision_metrics.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/exp2_domain_shift"),
        help="Directory to save evaluation artifacts",
    )
    args = parser.parse_args()

    # Fallback to .pt if .onnx not found or vice versa
    if not args.model.exists():
        pt_alt = args.model.with_suffix(".pt")
        if pt_alt.exists():
            args.model = pt_alt
        else:
            best_pt = args.model.parent / "vision_best.pt"
            if best_pt.exists():
                args.model = best_pt

    run_evaluation(
        model_path=args.model,
        classes_path=args.classes,
        mendeley_test_dir=args.mendeley_test,
        pv_metrics_path=args.pv_metrics,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
