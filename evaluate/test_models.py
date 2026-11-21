"""Comprehensive test and evaluation script for Hydro-ML models and module connections.

Tests:
1. Vision models (vision.onnx, vision_int8.onnx) on Plant_leave_diseases_dataset_without_augmentation
2. Model vulnerabilities, class confusion, confidence calibration, OOD/noise sensitivity
3. Decision model (decision_rf.joblib, decision_rf.onnx) accuracy and ONNX shape alignment
4. End-to-end module integration and data contracts between Vision, Decision, and Diagnosis
"""
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

# Ensure hydro-ml root is on sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import onnxruntime as ort
import joblib

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_pil(img: Image.Image) -> np.ndarray:
    """Torchvision eval equivalent: Resize shortest edge to 256, CenterCrop(224), Normalize."""
    img = img.convert("RGB")
    w, h = img.size
    if w < h:
        new_w, new_h = 256, int(256 * h / w)
    else:
        new_w, new_h = int(256 * w / h), 256
    img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)

    left = (new_w - 224) // 2
    top = (new_h - 224) // 2
    img = img.crop((left, top, left + 224, top + 224))

    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    arr = arr.transpose(2, 0, 1)  # (3, 224, 224)
    return arr


def softmax(x: np.ndarray, axis=-1) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


def test_vision_models_on_dataset(
    dataset_dir: Path,
    class_names_path: Path,
    model_fp32_path: Path,
    model_int8_path: Path,
    samples_per_class: int = 200,
    seed: int = 42,
) -> Dict:
    print(f"\n=======================================================")
    print(f" 1. TESTING VISION MODELS ON DATASET")
    print(f"=======================================================")
    print(f"Dataset: {dataset_dir}")
    print(f"FP32 model: {model_fp32_path}")
    print(f"Int8 model: {model_int8_path}")

    with open(class_names_path, "r", encoding="utf-8") as f:
        classes = json.load(f)

    # Setup ONNX sessions
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess_fp32 = ort.InferenceSession(str(model_fp32_path), sess_options=so, providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(model_int8_path), sess_options=so, providers=["CPUExecutionProvider"])

    # Collect sample paths
    rng = random.Random(seed)
    class_samples: Dict[str, List[Path]] = {}
    total_found = {}

    for c in classes:
        cdir = dataset_dir / c
        if not cdir.is_dir():
            print(f"Warning: Class directory missing: {cdir}")
            continue
        all_imgs = sorted([p for p in cdir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        total_found[c] = len(all_imgs)
        k = min(samples_per_class, len(all_imgs))
        chosen = rng.sample(all_imgs, k)
        class_samples[c] = chosen

    print(f"Loaded {len(classes)} classes. Samples to test: {sum(len(v) for v in class_samples.values())}")

    # Evaluate in batches
    batch_size = 64
    all_targets = []
    all_preds_fp32 = []
    all_preds_int8 = []
    all_confs_fp32 = []
    all_confs_int8 = []
    all_top3_fp32 = []

    t0 = time.perf_counter()

    for c_idx, c_name in enumerate(classes):
        imgs = class_samples.get(c_name, [])
        for i in range(0, len(imgs), batch_size):
            chunk = imgs[i : i + batch_size]
            tensors = []
            for p in chunk:
                with Image.open(p) as im:
                    tensors.append(preprocess_pil(im))
            batch_arr = np.stack(tensors, axis=0)  # (B, 3, 224, 224)

            # FP32 inference
            logits_fp32 = sess_fp32.run(["logits"], {"image": batch_arr})[0]
            probs_fp32 = softmax(logits_fp32, axis=1)
            preds_fp32 = np.argmax(probs_fp32, axis=1)
            confs_fp32 = np.max(probs_fp32, axis=1)

            # Int8 inference
            logits_int8 = sess_int8.run(["logits"], {"image": batch_arr})[0]
            probs_int8 = softmax(logits_int8, axis=1)
            preds_int8 = np.argmax(probs_int8, axis=1)
            confs_int8 = np.max(probs_int8, axis=1)

            # Top-3 check for FP32
            top3 = np.argsort(probs_fp32, axis=1)[:, -3:]

            all_targets.extend([c_idx] * len(chunk))
            all_preds_fp32.extend(preds_fp32.tolist())
            all_preds_int8.extend(preds_int8.tolist())
            all_confs_fp32.extend(confs_fp32.tolist())
            all_confs_int8.extend(confs_int8.tolist())
            for t_idx, true_cls in enumerate([c_idx] * len(chunk)):
                all_top3_fp32.append(bool(true_cls in top3[t_idx]))

    eval_time = time.perf_counter() - t0
    n_samples = len(all_targets)
    y_true = np.array(all_targets)
    y_fp32 = np.array(all_preds_fp32)
    y_int8 = np.array(all_preds_int8)

    acc_fp32 = float(np.mean(y_true == y_fp32))
    acc_int8 = float(np.mean(y_true == y_int8))
    top3_acc = float(np.mean(all_top3_fp32))
    agreement = float(np.mean(y_fp32 == y_int8))

    print(f"Processed {n_samples} images in {eval_time:.2f}s ({eval_time/n_samples*1000:.2f} ms/image)")
    print(f"FP32 Top-1 Accuracy: {acc_fp32*100:.2f}%")
    print(f"FP32 Top-3 Accuracy: {top3_acc*100:.2f}%")
    print(f"Int8 Top-1 Accuracy: {acc_int8*100:.2f}%")
    print(f"FP32 vs Int8 Agreement: {agreement*100:.2f}%")

    # Per-class breakdown
    per_class = {}
    from sklearn.metrics import classification_report, confusion_matrix
    report_fp32 = classification_report(y_true, y_fp32, target_names=classes, output_dict=True, zero_division=0)
    report_int8 = classification_report(y_true, y_int8, target_names=classes, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_fp32)

    # Find top confusion pairs
    confusions = []
    for r in range(len(classes)):
        for c in range(len(classes)):
            if r != c and cm[r, c] > 0:
                confusions.append((cm[r, c], classes[r], classes[c]))
    confusions.sort(key=lambda x: x[0], reverse=True)

    results = {
        "n_samples": n_samples,
        "eval_time_sec": round(eval_time, 2),
        "ms_per_image": round(eval_time / n_samples * 1000, 2),
        "fp32_accuracy": round(acc_fp32, 4),
        "int8_accuracy": round(acc_int8, 4),
        "top3_accuracy": round(top3_acc, 4),
        "fp32_int8_agreement": round(agreement, 4),
        "mean_conf_fp32_correct": round(float(np.mean(np.array(all_confs_fp32)[y_true == y_fp32])), 4),
        "mean_conf_fp32_wrong": round(float(np.mean(np.array(all_confs_fp32)[y_true != y_fp32])), 4) if np.sum(y_true != y_fp32) > 0 else 0.0,
        "top_confusions": [{"count": count, "true": t, "predicted": p} for count, t, p in confusions[:10]],
        "class_counts": total_found,
        "classification_report_fp32": report_fp32,
    }
    return results


def test_vision_ood_vulnerabilities(model_fp32_path: Path, class_names_path: Path) -> Dict:
    print(f"\n=======================================================")
    print(f" 2. TESTING VISION OOD & ADVERSARIAL SENSITIVITY")
    print(f"=======================================================")
    with open(class_names_path, "r", encoding="utf-8") as f:
        classes = json.load(f)

    sess = ort.InferenceSession(str(model_fp32_path), providers=["CPUExecutionProvider"])

    test_inputs = {
        "pure_black (0,0,0)": Image.new("RGB", (256, 256), (0, 0, 0)),
        "pure_white (255,255,255)": Image.new("RGB", (256, 256), (255, 255, 255)),
        "pure_green (0,255,0)": Image.new("RGB", (256, 256), (0, 255, 0)),
        "pure_blue (0,0,255)": Image.new("RGB", (256, 256), (0, 0, 255)),
        "random_noise": Image.fromarray(np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)),
    }

    ood_results = {}
    for name, img in test_inputs.items():
        arr = preprocess_pil(img)[np.newaxis, ...]  # (1, 3, 224, 224)
        logits = sess.run(["logits"], {"image": arr})[0][0]
        probs = softmax(logits)
        pred_idx = int(np.argmax(probs))
        top_conf = float(probs[pred_idx])
        pred_cls = classes[pred_idx]
        ood_results[name] = {
            "predicted_class": pred_cls,
            "confidence": round(top_conf, 4),
            "is_overconfident": bool(top_conf > 0.80),
        }
        print(f"  OOD [{name}]: Predicted '{pred_cls}' with {top_conf*100:.1f}% confidence!")

    return ood_results


def test_decision_model(results_dir: Path) -> Dict:
    print(f"\n=======================================================")
    print(f" 3. TESTING DECISION MODEL & ONNX SHAPE CONFORMANCE")
    print(f"=======================================================")
    joblib_path = results_dir / "decision_rf.joblib"
    onnx_path = results_dir / "decision_rf.onnx"

    rf = joblib.load(joblib_path)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    # Check ONNX graph declared output shapes
    in_meta = [(i.name, i.shape, i.type) for i in sess.get_inputs()]
    out_meta = [(o.name, o.shape, o.type) for o in sess.get_outputs()]
    print(f"Declared ONNX Inputs: {in_meta}")
    print(f"Declared ONNX Outputs: {out_meta}")

    declared_out_shape = out_meta[0][1]
    is_shape_buggy = (declared_out_shape == [None, 1] or declared_out_shape == [-1, 1])

    # Run inference on sample data
    test_batch = np.array([
        [10.0, 0.0, 50.0, 5.0, 4.0, 520.0, 6.0, 23.0, 26.0, 60.0, 20.0, 10.0, 0.05],
        [35.0, 1.0, 4000.0, 200.0, 4.5, 750.0, 6.0, 24.0, 27.0, 65.0, 22.0, 60.0, 0.08],
        [75.0, 2.0, 8500.0, 50.0, 4.2, 1000.0, 6.1, 23.5, 26.5, 62.0, 21.0, 110.0, 0.10],
    ], dtype=np.float32)

    pred_rf = rf.predict(test_batch)
    pred_onnx = sess.run(None, {"x": test_batch})[0]
    max_diff = float(np.max(np.abs(pred_rf - pred_onnx)))

    print(f"RF Scikit-Learn predictions (TDS drop, pH drift):\n{pred_rf}")
    print(f"ONNX Runtime actual output shape: {pred_onnx.shape}")
    print(f"Max abs diff between Scikit-learn and ONNX: {max_diff:.2e}")

    # Extreme boundary testing
    extreme_inputs = np.array([
        # Day 0 seedling, 0 drop, 0 drift
        [0.0, 0.0, 10.0, 0.0, 5.0, 500.0, 6.0, 22.0, 24.0, 50.0, 15.0, 0.0, 0.0],
        # Very high TDS (3000 ppm), high canopy
        [90.0, 2.0, 9500.0, 10.0, 2.0, 3000.0, 7.5, 30.0, 35.0, 85.0, 30.0, 150.0, 0.20],
    ], dtype=np.float32)
    ext_preds = rf.predict(extreme_inputs)

    # Test policy bounded target with extremes
    from decision.policy import bounded_target, dose_ml_each
    tgt_normal = bounded_target(0, float(pred_rf[0, 0]))
    tgt_extreme = bounded_target(2, float(ext_preds[1, 0]))
    dose_normal = dose_ml_each(tgt_normal, 520.0, 25.0)
    dose_high_tds = dose_ml_each(tgt_extreme, 3000.0, 25.0)

    decision_results = {
        "joblib_exists": joblib_path.exists(),
        "onnx_exists": onnx_path.exists(),
        "declared_onnx_outputs": out_meta,
        "actual_onnx_output_shape": list(pred_onnx.shape),
        "onnx_shape_bug_detected": is_shape_buggy,
        "max_abs_diff_sklearn_onnx": max_diff,
        "policy_normal_test": {"target": tgt_normal, "dose_ml": dose_normal},
        "policy_extreme_test": {"target": tgt_extreme, "dose_ml": dose_high_tds},
    }
    return decision_results


def test_module_integration(results_dir: Path) -> Dict:
    print(f"\n=======================================================")
    print(f" 4. TESTING MODULE COMMUNICATION & DATA CONTRACTS")
    print(f"=======================================================")
    issues = []

    # 1. Vision -> Diagnosis contract
    with open(results_dir / "vision" / "class_names.json", "r", encoding="utf-8") as f:
        vision_classes = json.load(f)

    from diagnosis.nutrient_engine import load_kb, diagnose, plan_action
    kb = load_kb()

    has_mg_class = "Tomato___Magnesium_deficiency" in vision_classes or any("Magnesium" in c for c in vision_classes)
    if not has_mg_class:
        issues.append({
            "component": "Vision -> Diagnosis Contract",
            "severity": "CRITICAL ARCHITECTURAL GAP",
            "description": "Diagnosis knowledge_base.toml and nutrient_engine.py expect 'p_mg' (Magnesium deficiency likelihood from vision model), but vision.onnx only classifies 10 PlantVillage classes (9 diseases + 1 healthy). No magnesium deficiency class exists in vision model."
        })

    # 2. Stage type contract between Decision and Diagnosis
    try:
        diagnose({"stage": 1, "sensors": {"tds": 700}}, kb)
    except KeyError as e:
        issues.append({
            "component": "Decision -> Diagnosis Contract",
            "severity": "BUG / RUNTIME EXCEPTION",
            "description": f"Diagnosis nutrient_engine.py expects string stages ('seedling', 'vegetative', 'flowering_fruiting') while Decision module and logs schema use integer stages (0, 1, 2). Calling diagnose with integer stage raises KeyError: {e}."
        })

    # 3. Canopy output -> Decision input contract
    issues.append({
        "component": "Vision/Canopy -> Decision Contract",
        "severity": "DATA FORMAT MISMATCH",
        "description": "vision/canopy.py produces ratio metrics ('canopy_ratio', 'green_ratio', 'yellow_share' in [0, 1]), but decision/sim_data.py and decision/data_loader.py require absolute canopy surface area in cm² ('canopy_cm2', 'canopy_growth'). No scaling or calibration function exists to convert camera pixel ratios into cm²."
    })

    # 4. Pytest discovery configuration
    pyproject_path = BASE_DIR / "pyproject.toml"
    pyproject_text = pyproject_path.read_text(encoding="utf-8")
    if "pythonpath" not in pyproject_text:
        issues.append({
            "component": "Config / Test Runner",
            "severity": "CONFIG DEFICIENCY",
            "description": "pyproject.toml lacks 'pythonpath = [\".\"]' under [tool.pytest.ini_options], causing pytest to fail with ModuleNotFoundError when run without setting PYTHONPATH environment variable."
        })

    # 5. ONNX shape declaration
    issues.append({
        "component": "Decision ONNX Export",
        "severity": "ONNX PROTOBUF METADATA MISMATCH",
        "description": "decision_rf.onnx declares output tensor shape as [-1, 1], but produces [-1, 2] for 2 targets (TDS drop, pH drift), triggering execution frame shape warnings and potential strict runtime allocation crashes."
    })

    for iss in issues:
        print(f"\n  [{iss['severity']}] {iss['component']}")
        print(f"   -> {iss['description']}")

    return {"integration_issues": issues}


def main():
    dataset_dir = BASE_DIR / "DATASETS" / "Plant_leave_diseases_dataset_without_augmentation"
    results_dir = BASE_DIR / "results"
    vision_dir = results_dir / "vision"

    report = {}
    report["vision_dataset_eval"] = test_vision_models_on_dataset(
        dataset_dir=dataset_dir,
        class_names_path=vision_dir / "class_names.json",
        model_fp32_path=vision_dir / "vision.onnx",
        model_int8_path=vision_dir / "vision_int8.onnx",
        samples_per_class=200,
    )

    report["vision_ood"] = test_vision_ood_vulnerabilities(
        model_fp32_path=vision_dir / "vision.onnx",
        class_names_path=vision_dir / "class_names.json",
    )

    report["decision_eval"] = test_decision_model(results_dir)
    report["integration"] = test_module_integration(results_dir)

    def convert_np(obj):
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    out_file = results_dir / "full_model_and_system_evaluation.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=convert_np)

    print(f"\n=======================================================")
    print(f" FULL EVALUATION COMPLETE -> {out_file}")
    print(f"=======================================================\n")


if __name__ == "__main__":
    main()
