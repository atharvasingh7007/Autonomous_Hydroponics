"""vision/train_vision.py — Enhanced MobileNetV3-Small training pipeline.

Features:
  - Experiment naming (--name) writing to results/<name>/
  - ImageFolder view support with train, val, and test splits (--data)
  - Class-weighted CrossEntropyLoss and WeightedRandomSampler (--weighting)
  - Label smoothing (--label-smoothing, default 0.1)
  - Mixed precision training on GPU (--amp)
  - Early stopping tracking validation macro-F1 (not just accuracy)
  - Per-source evaluation (PlantVillage vs Mendeley vs Combined)
  - Safe ONNX export (dynamo=False, wrapped in try/except)
  - Training class distribution and effective priors exported to results/<name>/train_distribution.json
"""
import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, models, transforms as T

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]


def compute_class_weights(dataset: datasets.ImageFolder) -> Tuple[torch.Tensor, dict]:
    """Compute balanced class weights: w_c = N / (C * N_c)."""
    targets = dataset.targets
    n_samples = len(targets)
    n_classes = len(dataset.classes)
    counts = Counter(targets)

    raw_counts = {dataset.classes[i]: counts.get(i, 0) for i in range(n_classes)}
    raw_priors = {dataset.classes[i]: round(counts.get(i, 0) / max(1, n_samples), 6) for i in range(n_classes)}

    weights = []
    effective_priors = {}
    weighted_sum = 0.0

    for i in range(n_classes):
        cnt = counts.get(i, 0)
        w = n_samples / (n_classes * max(1, cnt))
        weights.append(w)
        weighted_sum += cnt * w

    for i in range(n_classes):
        effective_priors[dataset.classes[i]] = round((counts.get(i, 0) * weights[i]) / max(1e-9, weighted_sum), 6)

    class_weights_dict = {dataset.classes[i]: round(weights[i], 4) for i in range(n_classes)}

    dist_info = {
        "total_train_samples": n_samples,
        "n_classes": n_classes,
        "raw_counts": raw_counts,
        "raw_priors": raw_priors,
        "class_weights": class_weights_dict,
        "effective_priors": effective_priors,
    }

    return torch.tensor(weights, dtype=torch.float32), dist_info


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    classes: List[str],
) -> dict:
    """Evaluate model on a DataLoader, returning predictions, labels, and per-source breakdown."""
    model.eval()
    all_targets = []
    all_preds = []
    all_sources = []  # 'pv', 'mendeley', or 'unknown'

    for batch in loader:
        if len(batch) == 3:
            images, targets, paths = batch
            for p in paths:
                fname = Path(p).name
                if fname.startswith("mendeley_"):
                    all_sources.append("mendeley")
                elif fname.startswith("pv_"):
                    all_sources.append("plantvillage")
                else:
                    all_sources.append("unknown")
        else:
            images, targets = batch
            all_sources.extend(["unknown"] * len(targets))

        images = images.to(device)
        logits = model(images)
        preds = logits.argmax(dim=1).cpu().tolist()

        all_preds.extend(preds)
        all_targets.extend(targets.tolist())

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    class_indices = list(range(len(classes)))

    overall_acc = float(np.mean(y_true == y_pred)) if len(y_true) > 0 else 0.0
    overall_macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0)) if len(y_true) > 0 else 0.0
    overall_report = classification_report(
        y_true, y_pred, labels=class_indices, target_names=classes, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=class_indices)

    # Per-source metrics if tagged
    sources = np.array(all_sources)
    source_metrics = {}
    for src in ["plantvillage", "mendeley"]:
        mask = sources == src
        if np.sum(mask) > 0:
            sub_true = y_true[mask]
            sub_pred = y_pred[mask]
            sub_acc = float(np.mean(sub_true == sub_pred))
            sub_f1 = float(f1_score(sub_true, sub_pred, labels=class_indices, average="macro", zero_division=0))
            source_metrics[src] = {
                "n_samples": int(np.sum(mask)),
                "accuracy": round(sub_acc, 4),
                "macro_f1": round(sub_f1, 4),
                "report": classification_report(
                    sub_true, sub_pred, labels=class_indices, target_names=classes, output_dict=True, zero_division=0
                ),
            }

    return {
        "accuracy": round(overall_acc, 4),
        "macro_f1": round(overall_macro_f1, 4),
        "report": overall_report,
        "confusion_matrix": cm.tolist(),
        "per_source": source_metrics,
        "n_samples": len(y_true),
    }


class ImageFolderWithPaths(datasets.ImageFolder):
    """ImageFolder that also returns the image file path for source identification."""
    def __getitem__(self, index):
        path, target = self.samples[index]
        sample = self.loader(path)
        if self.transform is not None:
            sample = self.transform(sample)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return sample, target, path


def export_onnx(model: nn.Module, out_path: Path, num_classes: int) -> Tuple[bool, str]:
    """Safe ONNX export using legacy TorchScript exporter (dynamo=False)."""
    try:
        model.eval().cpu()
        dummy = torch.randn(1, 3, 224, 224)
        try:
            torch.onnx.export(
                model,
                dummy,
                str(out_path),
                input_names=["image"],
                output_names=["logits"],
                dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                opset_version=17,
                dynamo=False,
            )
        except TypeError:
            torch.onnx.export(
                model,
                dummy,
                str(out_path),
                input_names=["image"],
                output_names=["logits"],
                dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                opset_version=17,
            )
        # Verify via onnxruntime
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        sess = ort.InferenceSession(str(out_path), sess_options=so, providers=["CPUExecutionProvider"])
        out = sess.run(None, {"image": dummy.numpy()})[0]
        assert out.shape == (1, num_classes), f"Unexpected ONNX shape: {out.shape}"
        return True, "ok"
    except Exception as e:
        return False, str(e)


def main():
    ap = argparse.ArgumentParser(description="Train MobileNetV3-Small with macro-F1 early stopping and taxonomy views.")
    ap.add_argument("--name", required=True, help="Experiment name, e.g. exp1_mendeley7 or exp3_unified12")
    ap.add_argument("--data", required=True, help="Path to dataset root containing train/, val/, test/")
    ap.add_argument("--classes", default=None, help="Optional class map config path")
    ap.add_argument("--out-base", default="results", help="Base output directory")
    ap.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    ap.add_argument("--batch", "--batch-size", dest="batch", type=int, default=32, help="Batch size")
    ap.add_argument("--lr", type=float, default=1e-3, help="Learning rate for classifier head")
    ap.add_argument("--finetune-lr", type=float, default=2e-4, help="Learning rate for backbone fine-tuning")
    ap.add_argument("--label-smoothing", type=float, default=0.1, help="Label smoothing for CrossEntropyLoss")
    ap.add_argument("--weighting", choices=["loss", "sampler", "none", "balanced"], default="loss", help="Class imbalance handling")
    ap.add_argument("--amp", action="store_true", help="Enable automatic mixed precision on GPU")
    ap.add_argument("--patience", type=int, default=3, help="Early stopping patience (epochs on val macro-F1)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    args = ap.parse_args()

    if args.weighting == "balanced":
        args.weighting = "loss"

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_dir = Path(args.data)
    out_dir = Path(args.out_base) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    test_dir = data_dir / "test"

    if not train_dir.is_dir() or not val_dir.is_dir():
        print(f"Error: {data_dir} must contain train/ and val/ subdirectories.", file=sys.stderr)
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("========================================================================")
    print(f" HYDROPONICS AI — VISION TRAINING PIPELINE: {args.name}")
    print(f" Data Directory    : {data_dir}")
    print(f" Output Directory  : {out_dir}")
    print(f" Device / MixedPrec: {device} / AMP={args.amp and device == 'cuda'}")
    print(f" Loss Weighting    : {args.weighting} (Label smoothing: {args.label_smoothing})")
    print(f" Best Selection    : Validation Macro-F1 (Early stopping patience: {args.patience})")
    print("========================================================================")

    # Transforms
    tf_train = T.Compose([
        T.RandomResizedCrop(224, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])
    tf_eval = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])

    ds_train = datasets.ImageFolder(str(train_dir), transform=tf_train)
    ds_val = ImageFolderWithPaths(str(val_dir), transform=tf_eval)
    ds_test = ImageFolderWithPaths(str(test_dir), transform=tf_eval) if test_dir.is_dir() else None

    classes = ds_train.classes
    num_classes = len(classes)
    print(f"\nLoaded {num_classes} classes: {classes}")
    print(f"Split sizes: Train={len(ds_train)}, Val={len(ds_val)}, Test={len(ds_test) if ds_test else 0}")

    # Compute weights & training distribution
    weights_tensor, dist_info = compute_class_weights(ds_train)
    dist_path = out_dir / "train_distribution.json"
    with open(dist_path, "w", encoding="utf-8") as f:
        json.dump(dist_info, f, indent=2)
    print(f"Saved training class distribution & effective priors -> {dist_path}")

    # Sampler / Loss setup
    nw = 0 if sys.platform.startswith("win") else 2
    if args.weighting == "sampler":
        sample_weights = [weights_tensor[t].item() for t in ds_train.targets]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        loader_train = DataLoader(ds_train, batch_size=args.batch, sampler=sampler, num_workers=nw)
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    elif args.weighting == "loss":
        loader_train = DataLoader(ds_train, batch_size=args.batch, shuffle=True, num_workers=nw)
        criterion = nn.CrossEntropyLoss(weight=weights_tensor.to(device), label_smoothing=args.label_smoothing)
    else:
        loader_train = DataLoader(ds_train, batch_size=args.batch, shuffle=True, num_workers=nw)
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    loader_val = DataLoader(ds_val, batch_size=args.batch, shuffle=False, num_workers=nw)
    loader_test = DataLoader(ds_test, batch_size=args.batch, shuffle=False, num_workers=nw) if ds_test else None

    # Model architecture
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    model.to(device)

    try:
        scaler = torch.amp.GradScaler("cuda", enabled=(args.amp and device == "cuda"))
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=(args.amp and device == "cuda"))

    # Stage 1: Freeze backbone, train head
    print("\n--- Phase 1: Training classifier head ---")
    for p in model.features.parameters():
        p.requires_grad = False
    opt_head = torch.optim.AdamW(model.classifier.parameters(), lr=args.lr, weight_decay=1e-4)

    head_epochs = max(1, args.epochs // 3)
    for ep in range(head_epochs):
        model.train()
        running_loss = 0.0
        for x, y in loader_train:
            x, y = x.to(device), y.to(device)
            opt_head.zero_grad()
            with torch.amp.autocast(device_type="cuda", enabled=(args.amp and device == "cuda")):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt_head)
            scaler.update()
            running_loss += loss.item() * len(y)
        print(f"  Head Epoch {ep+1}/{head_epochs} — Loss: {running_loss / len(ds_train):.4f}")

    # Stage 2: Fine-tune backbone with early stopping on macro-F1
    print("\n--- Phase 2: Fine-tuning backbone (last 4 blocks) with Macro-F1 Early Stopping ---")
    for p in model.features[-4:].parameters():
        p.requires_grad = True

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt_tune = torch.optim.AdamW(trainable_params, lr=args.finetune_lr, weight_decay=1e-4)

    best_macro_f1 = -1.0
    best_weights_path = out_dir / f"{args.name}_best.pt"
    patience_counter = 0
    tune_epochs = args.epochs - head_epochs

    for ep in range(tune_epochs):
        model.train()
        running_loss = 0.0
        for x, y in loader_train:
            x, y = x.to(device), y.to(device)
            opt_tune.zero_grad()
            with torch.amp.autocast(device_type="cuda", enabled=(args.amp and device == "cuda")):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt_tune)
            scaler.update()
            running_loss += loss.item() * len(y)

        val_eval = evaluate_model(model, loader_val, device, classes)
        val_f1 = val_eval["macro_f1"]
        val_acc = val_eval["accuracy"]
        print(f"  Finetune Epoch {ep+1}/{tune_epochs} — Train Loss: {running_loss / len(ds_train):.4f} | Val Acc: {val_acc*100:.2f}% | Val Macro-F1: {val_f1*100:.2f}%")

        if val_f1 > best_macro_f1:
            best_macro_f1 = val_f1
            torch.save(model.state_dict(), best_weights_path)
            torch.save(model.state_dict(), out_dir / "vision_best.pt")
            print(f"    ⭐ Improved Macro-F1: {best_macro_f1*100:.2f}% -> Saved {best_weights_path.name}")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"  Early stopping triggered after {patience_counter} epochs without Macro-F1 improvement.")
                break

    # Load best checkpoint for final evaluation
    print(f"\nLoading best checkpoint ({best_weights_path.name}) for evaluation...")
    model.load_state_dict(torch.load(best_weights_path, map_location=device))

    # Evaluate on Validation and Test sets
    val_final = evaluate_model(model, loader_val, device, classes)
    test_final = evaluate_model(model, loader_test, device, classes) if loader_test else None

    # Plot Confusion Matrix
    cm_data = np.array(val_final["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm_data, cmap="Greens")
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    short_labels = [c.replace("Tomato___", "")[:12] for c in classes]
    ax.set_xticklabels(short_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(short_labels, fontsize=8)
    ax.set_title(f"{args.name} Validation Confusion Matrix\nVal Acc: {val_final['accuracy']*100:.2f}% | Macro-F1: {val_final['macro_f1']*100:.2f}%")
    fig.tight_layout()
    cm_path = out_dir / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=140)
    plt.close(fig)

    # Save class names JSON
    class_names_path = out_dir / "class_names.json"
    with open(class_names_path, "w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)

    # Safe ONNX export
    onnx_path = out_dir / "vision.onnx"
    onnx_ok, onnx_msg = export_onnx(model, onnx_path, num_classes)
    if onnx_ok:
        try:
            shutil.copy2(onnx_path, out_dir / "model.onnx")
        except Exception:
            pass
    print(f"ONNX export status: {onnx_msg} -> {onnx_path if onnx_ok else ''}")

    # Compile final metrics JSON
    metrics = {
        "experiment_name": args.name,
        "classes": classes,
        "num_classes": num_classes,
        "validation": val_final,
        "test": test_final,
        "best_val_macro_f1": best_macro_f1,
        "onnx_export": onnx_msg,
        "training_distribution_file": str(dist_path.name),
    }

    metrics_file = out_dir / f"{args.name}_metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n========================================================================")
    print(f" EXPERIMENT {args.name} FINISHED SUCCESSFULLY")
    print(f" Best Val Macro-F1 : {best_macro_f1*100:.2f}%")
    print(f" Val Accuracy      : {val_final['accuracy']*100:.2f}%")
    if test_final:
        print(f" Test Accuracy     : {test_final['accuracy']*100:.2f}% (Macro-F1: {test_final['macro_f1']*100:.2f}%)")
    print(f" Metrics Saved     : {metrics_file}")
    print(f" Model Artifacts   : {best_weights_path.name}, {onnx_path.name}")
    print("========================================================================\n")


if __name__ == "__main__":
    main()
