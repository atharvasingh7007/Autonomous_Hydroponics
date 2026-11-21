"""Grad-CAM visualization and CPU latency benchmarking for MobileNetV3 vision models.

Grad-CAM:
  Computes gradient-weighted class activation mapping on MobileNetV3-Small features[-1]
  to visualize whether the model attends to leaf lesions/symptoms or background artifacts.
  Saves 12 individual test-image overlays to results/<name>/gradcam/ and a 12-image grid.

Latency Benchmark:
  Measures ONNX Runtime CPU latency across 100 warm iterations:
  computes p50, p90, p95, p99, mean, and std (ms).
  Saves to results/<name>/latency_metrics.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torchvision.models as models

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, input_tensor: torch.Tensor, target_class: Optional[int] = None) -> Tuple[np.ndarray, int, float]:
        self.model.eval()
        self.model.zero_grad()

        logits = self.model(input_tensor)
        probs = torch.softmax(logits, dim=-1)

        if target_class is None:
            target_class = int(torch.argmax(logits, dim=-1).item())

        confidence = float(probs[0, target_class].item())

        score = logits[0, target_class]
        score.backward()

        # Channel weights via global average pooling of gradients
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = torch.relu(cam)

        cam_np = cam.detach().cpu().numpy()[0, 0]
        # Normalize to [0, 1]
        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max > cam_min:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)

        return cam_np, target_class, confidence


def load_model_for_gradcam(weights_path: Path, num_classes: int) -> torch.nn.Module:
    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[3].in_features
    model.classifier[3] = torch.nn.Linear(in_features, num_classes)

    if weights_path.suffix.lower() == ".pt":
        state = torch.load(weights_path, map_location="cpu")
        model.load_state_dict(state)
    elif weights_path.suffix.lower() == ".onnx":
        pt_alt = weights_path.with_suffix(".pt")
        if pt_alt.exists():
            state = torch.load(pt_alt, map_location="cpu")
            model.load_state_dict(state)
        else:
            best_pt = weights_path.parent / "vision_best.pt"
            if best_pt.exists():
                state = torch.load(best_pt, map_location="cpu")
                model.load_state_dict(state)
            else:
                raise FileNotFoundError(f"PyTorch weights (.pt) needed for Grad-CAM backward pass: {weights_path}")
    return model


def preprocess_tensor(img_path: Path) -> Tuple[torch.Tensor, Image.Image]:
    raw_img = Image.open(img_path).convert("RGB")
    w, h = raw_img.size
    if w < h:
        new_w, new_h = 256, int(256 * h / w)
    else:
        new_w, new_h = int(256 * w / h), 256
    img_resized = raw_img.resize((new_w, new_h), Image.BILINEAR)

    left = (new_w - 224) // 2
    top = (new_h - 224) // 2
    cropped = img_resized.crop((left, top, left + 224, top + 224))

    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    arr = arr.transpose(2, 0, 1)[np.newaxis, ...]
    tensor = torch.from_numpy(arr).float()
    return tensor, cropped


def overlay_cam_on_image(img_pil: Image.Image, cam: np.ndarray, alpha: float = 0.5) -> Image.Image:
    # Resize cam to image size
    cam_pil = Image.fromarray((cam * 255).astype(np.uint8)).resize(img_pil.size, Image.BILINEAR)
    cam_resized = np.array(cam_pil) / 255.0

    cmap = plt.get_cmap("jet")
    heatmap = cmap(cam_resized)[:, :, :3]  # drop alpha, shape (H, W, 3) in [0, 1]

    img_np = np.array(img_pil) / 255.0
    blended = (1.0 - alpha) * img_np + alpha * heatmap
    blended = np.clip(blended * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def run_gradcam(
    weights_path: Path,
    classes_path: Path,
    test_dir: Path,
    out_dir: Path,
    experiment_name: str,
    num_samples: int = 12,
) -> List[Dict]:
    gradcam_dir = out_dir / "gradcam"
    gradcam_dir.mkdir(parents=True, exist_ok=True)

    with open(classes_path, "r") as f:
        class_names: List[str] = json.load(f)

    model = load_model_for_gradcam(weights_path, len(class_names))
    target_layer = model.features[-1]
    cam_engine = GradCAM(model, target_layer)

    # Collect test images across classes
    images_by_class: Dict[str, List[Path]] = {c: [] for c in class_names}
    for c in class_names:
        c_dir = test_dir / c
        if not c_dir.is_dir():
            # Support canonical alias (e.g. Bacterial_spot for Tomato___Bacterial_spot)
            for sub in test_dir.iterdir():
                if sub.is_dir() and (sub.name in c or c.replace("Tomato___", "") in sub.name):
                    c_dir = sub
                    break
        if not c_dir.is_dir():
            continue
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
            images_by_class[c].extend(list(c_dir.glob(ext)))

    # Select representative test images
    selected_items: List[Tuple[Path, str]] = []
    # First pick 1 from each class that has images
    for c in class_names:
        if images_by_class[c]:
            selected_items.append((images_by_class[c][0], c))
            if len(selected_items) == num_samples:
                break

    # If still under num_samples, cycle through remaining images
    idx = 1
    while len(selected_items) < num_samples:
        added = False
        for c in class_names:
            if len(images_by_class[c]) > idx:
                selected_items.append((images_by_class[c][idx], c))
                added = True
                if len(selected_items) == num_samples:
                    break
        idx += 1
        if not added:
            break

    print(f"Generating Grad-CAM for {len(selected_items)} images ({experiment_name})...")

    results = []
    grid_data = []

    for i, (img_path, true_cls) in enumerate(selected_items):
        tensor_in, cropped_pil = preprocess_tensor(img_path)
        true_idx = class_names.index(true_cls) if true_cls in class_names else 0

        cam, pred_idx, confidence = cam_engine.generate(tensor_in, target_class=None)
        pred_cls = class_names[pred_idx]

        overlay_pil = overlay_cam_on_image(cropped_pil, cam, alpha=0.55)

        # Save individual PNG
        clean_cls_name = true_cls.replace("___", "_").replace(" ", "_")
        filename = f"cam_{i+1:02d}_{clean_cls_name}.png"
        save_path = gradcam_dir / filename

        # Create 2-panel figure (original vs Grad-CAM)
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
        axes[0].imshow(cropped_pil)
        axes[0].set_title(f"True: {true_cls[:18]}", fontsize=9)
        axes[0].axis("off")

        axes[1].imshow(overlay_pil)
        match_color = "green" if pred_cls == true_cls else "red"
        axes[1].set_title(f"Pred: {pred_cls[:18]}\nConf: {confidence*100:.1f}%", fontsize=9, color=match_color)
        axes[1].axis("off")

        fig.tight_layout()
        fig.savefig(save_path, dpi=120)
        plt.close(fig)

        meta = {
            "image_index": i + 1,
            "filename": filename,
            "path": str(save_path),
            "true_class": true_cls,
            "pred_class": pred_cls,
            "confidence": confidence,
            "is_correct": bool(pred_cls == true_cls),
        }
        results.append(meta)
        grid_data.append((cropped_pil, overlay_pil, meta))

    # Generate 12-image summary grid
    if grid_data:
        n = len(grid_data)
        cols = 4
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 3.5))
        axes = np.atleast_2d(axes)

        for idx, (orig, overlay, m) in enumerate(grid_data):
            r, c = divmod(idx, cols)
            ax = axes[r, c]
            ax.imshow(overlay)
            color = "darkgreen" if m["is_correct"] else "crimson"
            ax.set_title(f"T: {m['true_class'][:14]}\nP: {m['pred_class'][:14]} ({m['confidence']*100:.0f}%)", fontsize=8, color=color, fontweight="bold")
            ax.axis("off")

        # Hide any unused subplots
        for idx in range(n, rows * cols):
            r, c = divmod(idx, cols)
            axes[r, c].axis("off")

        fig.suptitle(f"Grad-CAM 12-Image Saliency Grid ({experiment_name})", fontsize=14, fontweight="bold")
        fig.tight_layout()
        grid_path = gradcam_dir / "gradcam_grid.png"
        fig.savefig(grid_path, dpi=150)
        plt.close(fig)

    with open(gradcam_dir / "gradcam_summary.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"Saved {len(results)} Grad-CAM figures and summary grid to: {gradcam_dir}")
    return results


def benchmark_cpu_latency(onnx_path: Path, out_dir: Path, iterations: int = 100) -> Dict:
    import onnxruntime as ort

    print(f"Benchmarking CPU latency for {onnx_path.name} ({iterations} runs)...")
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    dummy_input = np.random.randn(1, 3, 224, 224).astype(np.float32)

    # Warmup 10 iterations
    for _ in range(10):
        _ = session.run([output_name], {input_name: dummy_input})

    # Timed runs
    latencies = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        _ = session.run([output_name], {input_name: dummy_input})
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)  # ms

    latencies = np.array(latencies)
    metrics = {
        "model": onnx_path.name,
        "iterations": iterations,
        "mean_ms": float(np.mean(latencies)),
        "std_ms": float(np.std(latencies)),
        "p50_ms": float(np.percentile(latencies, 50)),
        "p90_ms": float(np.percentile(latencies, 90)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "p99_ms": float(np.percentile(latencies, 99)),
        "min_ms": float(np.min(latencies)),
        "max_ms": float(np.max(latencies)),
        "fps_estimate": float(1000.0 / np.mean(latencies)),
    }

    out_file = out_dir / "latency_metrics.json"
    with open(out_file, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Latency: p50={metrics['p50_ms']:.2f}ms | p95={metrics['p95_ms']:.2f}ms | mean={metrics['mean_ms']:.2f}ms ({metrics['fps_estimate']:.1f} FPS)")
    print(f"Saved to: {out_file}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Grad-CAM analysis and CPU latency benchmark.")
    parser.add_argument("--name", type=str, default="vision", help="Experiment name")
    parser.add_argument("--model", type=Path, default=Path("results/vision/vision.onnx"), help="Model path")
    parser.add_argument("--classes", type=Path, default=Path("results/vision/class_names.json"), help="Classes json")
    parser.add_argument("--test-dir", type=Path, required=True, help="Test dataset path")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory")
    parser.add_argument("--num-samples", type=int, default=12, help="Number of Grad-CAM samples")
    parser.add_argument("--benchmark-latency", action="store_true", help="Run CPU latency benchmark")
    args = parser.parse_args()

    out_dir = args.out_dir or Path(f"results/{args.name}")

    run_gradcam(
        weights_path=args.model,
        classes_path=args.classes,
        test_dir=args.test_dir,
        out_dir=out_dir,
        experiment_name=args.name,
        num_samples=args.num_samples,
    )

    if args.benchmark_latency:
        candidates = [
            args.model if args.model.suffix.lower() == ".onnx" else args.model.with_suffix(".onnx"),
            args.model.parent / "vision.onnx",
            args.model.parent / "model.onnx",
        ]
        benchmarked = False
        for c in candidates:
            if c.exists():
                benchmark_cpu_latency(c, out_dir)
                benchmarked = True
                break
        if not benchmarked:
            print(f"Notice: ONNX model not found for latency benchmark in {args.model.parent}")


if __name__ == "__main__":
    main()
