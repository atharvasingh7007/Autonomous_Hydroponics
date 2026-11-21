"""Inference script: load vision.onnx (or vision_int8.onnx) and predict on one image.

Usage:
    python infer_vision.py --model ../results/vision/vision.onnx \
                           --classes ../results/vision/class_names.json \
                           --image /path/to/leaf.jpg

Prints the predicted class name and confidence score.

This script is the reference implementation for what the Rust daemon (pi-daemon/src/vision.rs)
must replicate. The preprocessing steps MUST match exactly:
  1. Resize shortest edge to 256 px
  2. Centre-crop to 224x224
  3. Convert to float32, divide by 255
  4. Normalise with ImageNet mean/std: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
  5. Transpose to CHW, add batch dimension → shape (1, 3, 224, 224)
  6. Run ONNX session with input name "image", output name "logits"
  7. Apply softmax, take argmax for class, take max for confidence

See train_vision.py for the training-time transform for reference.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(image_path: str) -> np.ndarray:
    """Reproduce the torchvision eval transform: Resize(256) → CenterCrop(224) → Normalize."""
    img = Image.open(image_path).convert("RGB")

    # Resize shortest edge to 256 (torchvision Resize(256) behaviour)
    w, h = img.size
    if w < h:
        new_w, new_h = 256, int(256 * h / w)
    else:
        new_w, new_h = int(256 * w / h), 256
    img = img.resize((new_w, new_h), Image.BILINEAR)

    # Centre crop to 224×224
    left = (new_w - 224) // 2
    top  = (new_h - 224) // 2
    img = img.crop((left, top, left + 224, top + 224))

    # To float32 [0, 1], CHW, normalise
    arr = np.asarray(img, dtype=np.float32) / 255.0        # HWC
    arr = (arr - MEAN) / STD                                # normalise
    arr = arr.transpose(2, 0, 1)[np.newaxis, ...]          # → (1, 3, H, W)
    return arr


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def main():
    ap = argparse.ArgumentParser(description="Reference ONNX inference for the vision model.")
    ap.add_argument("--model",   required=True, help="Path to vision.onnx or vision_int8.onnx")
    ap.add_argument("--classes", required=True, help="Path to class_names.json")
    ap.add_argument("--image",   required=True, help="Path to input image")
    a = ap.parse_args()

    # Validate inputs
    for p in [a.model, a.classes, a.image]:
        if not Path(p).exists():
            print(f"ERROR: File not found: {p}", file=sys.stderr)
            sys.exit(1)

    try:
        import onnxruntime as ort
    except ImportError:
        print("ERROR: onnxruntime is not installed. Run: pip install onnxruntime", file=sys.stderr)
        sys.exit(1)

    # Check leaf canopy coverage to guard against OOD false-positive diagnoses
    try:
        from canopy import canopy_metrics
        cm = canopy_metrics(a.image)
        if cm["canopy_ratio"] < 0.05:
            print(f"WARNING: Low plant canopy detected ({cm['canopy_ratio']*100:.1f}%). "
                  "Image may be non-leaf, background, or out-of-distribution.\n", file=sys.stderr)
    except Exception:
        pass

    classes = json.loads(Path(a.classes).read_text())
    sess = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])

    inp = preprocess(a.image)
    logits = sess.run(["logits"], {"image": inp})[0][0]  # shape (num_classes,)
    probs = softmax(logits)
    idx = int(probs.argmax())

    print(f"Model        : {a.model}")
    print(f"Image        : {a.image}")
    print(f"Prediction   : {classes[idx]}")
    print(f"Confidence   : {probs[idx]:.4f}  ({probs[idx]*100:.1f}%)")
    print()
    print("Top-3:")
    top3 = probs.argsort()[::-1][:3]
    for i in top3:
        print(f"  {classes[i]:<55}  {probs[i]:.4f}")


if __name__ == "__main__":
    main()
