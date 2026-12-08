"""Build lightweight runtime Tomato-Leaf Guardrail artifacts from existing vision_best.pt.

Zero CNN training is performed:
  1. Wraps the already-trained MobileNetV3-Small (exp3_unified12/vision_best.pt)
     to export vision_guard.onnx returning (logits, pool_576, mid_f6_48).
  2. Extracts tomato class prototypes (cosine centroids) from unified12/train.
  3. Fits a fast linear projection between tomato leaves and non-tomato crop leaves
     (if Plant_leaf_diseases_dataset_without_augmentation.zip is available)
     and saves weights to config/tomato_guardrail.npz for pure-numpy/ONNX inference.
"""
import io
import os
import sys
import glob
import zipfile
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms as T
from PIL import Image
from sklearn.linear_model import LogisticRegression

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))
from diagnosis.model_adapter import UNIFIED_12_CLASSES


class GuardrailWrapper(nn.Module):
    """Wraps MobileNetV3-Small to emit logits, avgpool (576-d), and mid features[6] (48-d)."""

    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.features = base_model.features
        self.avgpool = base_model.avgpool
        self.classifier = base_model.classifier

    def forward(self, x: torch.Tensor):
        f6 = None
        for idx, layer in enumerate(self.features):
            x = layer(x)
            if idx == 6:
                f6 = x.mean(dim=[2, 3])
        pool = self.avgpool(x).flatten(1)
        logits = self.classifier(pool)
        return logits, pool, f6


def main():
    ckpt_path = BASE_DIR / "results" / "exp3_unified12" / "vision_best.pt"
    guard_onnx_path = BASE_DIR / "results" / "exp3_unified12" / "vision_guard.onnx"
    npz_path = BASE_DIR / "config" / "tomato_guardrail.npz"

    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = state.get("model_state_dict", state.get("state_dict", state)) if isinstance(state, dict) else state

    base = models.mobilenet_v3_small(weights=None)
    base.classifier[3] = nn.Linear(base.classifier[3].in_features, len(UNIFIED_12_CLASSES))
    base.load_state_dict(sd, strict=True)
    base.eval()

    wrapper = GuardrailWrapper(base).eval()

    # 1. Export vision_guard.onnx
    dummy = torch.randn(1, 3, 224, 224)
    try:
        torch.onnx.export(
            wrapper,
            dummy,
            str(guard_onnx_path),
            input_names=["image"],
            output_names=["logits", "pool", "f6"],
            dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}, "pool": {0: "batch"}, "f6": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            wrapper,
            dummy,
            str(guard_onnx_path),
            input_names=["image"],
            output_names=["logits", "pool", "f6"],
            dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}, "pool": {0: "batch"}, "f6": {0: "batch"}},
            opset_version=17,
        )
    print(f"Exported {guard_onnx_path} ({guard_onnx_path.stat().st_size / 1e6:.2f} MB)")

    import onnxruntime as ort
    sess = ort.InferenceSession(str(guard_onnx_path), providers=["CPUExecutionProvider"])

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def preprocess(img: Image.Image) -> np.ndarray:
        rgb = img.convert("RGB")
        w, h = rgb.size
        if w < h:
            nw, nh = 256, max(224, int(round(256 * h / w)))
        else:
            nw, nh = max(224, int(round(256 * w / h))), 256
        rgb = rgb.resize((nw, nh), Image.Resampling.BILINEAR)
        left, top = (nw - 224) // 2, (nh - 224) // 2
        rgb = rgb.crop((left, top, left + 224, top + 224))
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        arr = (arr - mean) / std
        return arr.transpose(2, 0, 1)[np.newaxis, ...]

    def get_feats(img: Image.Image):
        logits, pool, f6 = sess.run(None, {"image": preprocess(img)})
        p = pool[0] / (np.linalg.norm(pool[0]) + 1e-8)
        m = f6[0] / (np.linalg.norm(f6[0]) + 1e-8)
        return np.concatenate([p, m * 0.6]), p

    # 2. Compute tomato class centroids + training embeddings from unified12/train
    X_tom, X_oth = [], []
    pool_by_cls = {c: [] for c in UNIFIED_12_CLASSES}
    train_dir = BASE_DIR / "data" / "unified12" / "train"
    for c in UNIFIED_12_CLASSES:
        files = sorted((train_dir / c).glob("*"))[:80]
        for f in files:
            jf, p = get_feats(Image.open(f))
            X_tom.append(jf)
            pool_by_cls[c].append(p)

    centroids = np.stack([np.mean(pool_by_cls[c], axis=0) for c in UNIFIED_12_CLASSES]).astype(np.float32)
    centroids /= (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-8)

    # 3. Fit linear tomato-vs-other-plant boundary using non-tomato crops in Downloads zip
    zpath = Path(os.path.expanduser("~/Downloads/Plant_leaf_diseases_dataset_without_augmentation.zip"))
    has_plant_clf = False
    clf_coef = np.zeros((1, X_tom[0].shape[0]), dtype=np.float32)
    clf_intercept = np.zeros((1,), dtype=np.float32)

    if zpath.exists():
        with zipfile.ZipFile(zpath, "r") as zf:
            by_folder = {}
            for n in zf.namelist():
                if not n.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                folder = n.split("/")[-2] if "/" in n else ""
                if "tomato" in folder.lower() or "background" in folder.lower():
                    continue
                by_folder.setdefault(folder, []).append(n)
            for folder, files in sorted(by_folder.items()):
                for n in files[:25]:
                    jf, _ = get_feats(Image.open(io.BytesIO(zf.read(n))))
                    X_oth.append(jf)

        X = np.vstack([np.stack(X_tom), np.stack(X_oth)])
        y = np.array([1] * len(X_tom) + [0] * len(X_oth))
        clf = LogisticRegression(C=3.0, max_iter=1000).fit(X, y)
        has_plant_clf = True
        clf_coef = clf.coef_.astype(np.float32)
        clf_intercept = clf.intercept_.astype(np.float32)
        print(f"Fitted plant boundary on {len(X_tom)} tomato vs {len(X_oth)} other-crop leaves (acc={clf.score(X, y)*100:.1f}%)")

    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        npz_path,
        centroids=centroids,
        clf_coef=clf_coef,
        clf_intercept=clf_intercept,
        has_plant_clf=np.array([1 if has_plant_clf else 0], dtype=np.int32),
    )
    print(f"Saved guardrail prototypes -> {npz_path}")


if __name__ == "__main__":
    main()
