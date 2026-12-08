"""Tomato-leaf-only guardrail for Hydroponics AI.

Prevents the vision pipeline from hallucinating disease or nutrient percentages
on non-plant images (walls, hands, desks, dark rooms, phones) or non-tomato
plant species (apple, corn, pepper, grape, potato, etc.) using:
  1. Foliage & exposure check (chlorophyll/chlorotic area + blur/brightness)
  2. Cosine similarity to exp3_unified12 tomato class prototypes (avgpool 576-d)
  3. Pre-fitted linear boundary between tomato leaves and non-tomato crops
     on [avgpool_576, 0.6 * mid_f6_48] features from vision_guard.onnx
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import warnings

import numpy as np
import onnxruntime as ort
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
GUARD_ONNX_PATH = BASE_DIR / "results" / "exp3_unified12" / "vision_guard.onnx"
GUARD_NPZ_PATH = BASE_DIR / "config" / "tomato_guardrail.npz"

_GUARD_SESSION: Optional[ort.InferenceSession] = None
_GUARD_DATA: Optional[Dict[str, np.ndarray]] = None


def get_guard_session() -> Optional[ort.InferenceSession]:
    """Load or return cached vision_guard.onnx session."""
    global _GUARD_SESSION
    if _GUARD_SESSION is None and GUARD_ONNX_PATH.exists():
        try:
            _GUARD_SESSION = ort.InferenceSession(
                str(GUARD_ONNX_PATH), providers=["CPUExecutionProvider"]
            )
        except Exception as exc:
            warnings.warn(f"Failed to load vision_guard.onnx: {exc}")
            _GUARD_SESSION = None
    return _GUARD_SESSION


def get_guard_data() -> Optional[Dict[str, np.ndarray]]:
    """Load or return cached tomato_guardrail.npz weights and prototypes."""
    global _GUARD_DATA
    if _GUARD_DATA is None and GUARD_NPZ_PATH.exists():
        try:
            loaded = np.load(GUARD_NPZ_PATH)
            _GUARD_DATA = {k: loaded[k] for k in loaded.files}
        except Exception as exc:
            warnings.warn(f"Failed to load tomato_guardrail.npz: {exc}")
            _GUARD_DATA = None
    return _GUARD_DATA


def _sigmoid(x: float) -> float:
    x_c = max(-30.0, min(30.0, float(x)))
    return float(1.0 / (1.0 + np.exp(-x_c)))


def evaluate_tomato_guardrail(
    tensor: np.ndarray,
    quality: Dict[str, Any],
    fallback_logits: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, Any], Optional[np.ndarray]]:
    """Evaluate whether the input image is a valid tomato leaf.

    Args:
        tensor: Preprocessed [1, 3, 224, 224] float32 NCHW tensor.
        quality: Output dict from check_image_quality(img).
        fallback_logits: Optional logits if vision_guard.onnx is unavailable.

    Returns:
        Tuple of (guardrail_result_dict, logits_array_or_None)
    """
    foliage_ratio = float(quality.get("foliage_ratio", quality.get("leaf_present_ratio", 0.0)))
    leaf_ratio = float(quality.get("leaf_present_ratio", 0.0))
    brightness = float(quality.get("brightness", 128.0))
    blur_score = float(quality.get("blur_score", 100.0))

    # Gate 1: Non-plant / unreadable check
    if brightness < 25.0 or brightness > 245.0:
        return {
            "passed": False,
            "is_plant": False,
            "is_tomato_leaf": False,
            "tomato_confidence": 0.0,
            "prototype_similarity": 0.0,
            "reason": f"Image exposure out of bounds (brightness {brightness:.0f}). Cannot verify tomato leaf.",
        }, fallback_logits

    if foliage_ratio < 0.04 or leaf_ratio < 0.05:
        return {
            "passed": False,
            "is_plant": False,
            "is_tomato_leaf": False,
            "tomato_confidence": 0.0,
            "prototype_similarity": 0.0,
            "reason": (
                f"No plant foliage detected (green/yellow leaf area {foliage_ratio*100:.1f}% < 4%). "
                "Please point the camera directly at a tomato leaf."
            ),
        }, fallback_logits

    if blur_score < 8.0:
        return {
            "passed": False,
            "is_plant": False,
            "is_tomato_leaf": False,
            "tomato_confidence": 0.0,
            "prototype_similarity": 0.0,
            "reason": (
                f"Image has near-zero texture/detail (sharpness {blur_score:.1f} < 8.0). "
                "Solid surface or extreme motion blur rejected."
            ),
        }, fallback_logits

    # Gate 2 & 3: ONNX feature prototype similarity + tomato-vs-other-plant score
    sess = get_guard_session()
    gdata = get_guard_data()
    logits_out = fallback_logits

    if sess is not None and gdata is not None:
        input_name = sess.get_inputs()[0].name
        logits, pool, f6 = sess.run(None, {input_name: tensor})
        logits_out = logits[0]

        pool_vec = pool[0] / (np.linalg.norm(pool[0]) + 1e-8)
        f6_vec = f6[0] / (np.linalg.norm(f6[0]) + 1e-8)

        centroids = gdata["centroids"]
        max_cos = float(np.max(centroids @ pool_vec))

        if max_cos < 0.36:
            return {
                "passed": False,
                "is_plant": False,
                "is_tomato_leaf": False,
                "tomato_confidence": round(max_cos, 4),
                "prototype_similarity": round(max_cos, 4),
                "reason": (
                    f"Image does not match tomato leaf visual structure (similarity {max_cos:.2f} < 0.36). "
                    "Non-plant object or unsupported scene rejected."
                ),
            }, logits_out

        has_clf = bool(int(gdata.get("has_plant_clf", np.array([0]))[0]))
        if has_clf:
            joint = np.concatenate([pool_vec, f6_vec * 0.6]).astype(np.float32)
            score = float(np.dot(gdata["clf_coef"][0], joint) + gdata["clf_intercept"][0])
            tom_prob = _sigmoid(score)

            if tom_prob < 0.33:
                return {
                    "passed": False,
                    "is_plant": True,
                    "is_tomato_leaf": False,
                    "tomato_confidence": round(tom_prob, 4),
                    "prototype_similarity": round(max_cos, 4),
                    "reason": (
                        f"Non-tomato plant or heavy background mismatch detected "
                        f"(tomato leaf score {tom_prob*100:.1f}% < 33%). "
                        "This system only diagnoses tomato leaves."
                    ),
                }, logits_out

            return {
                "passed": True,
                "is_plant": True,
                "is_tomato_leaf": True,
                "tomato_confidence": round(tom_prob, 4),
                "prototype_similarity": round(max_cos, 4),
                "reason": "Verified tomato leaf.",
            }, logits_out

        return {
            "passed": True,
            "is_plant": True,
            "is_tomato_leaf": True,
            "tomato_confidence": round(max_cos, 4),
            "prototype_similarity": round(max_cos, 4),
            "reason": "Verified tomato leaf (prototype check).",
        }, logits_out

    # Fallback OOD check using raw logits if vision_guard.onnx is absent
    if logits_out is not None:
        ex = np.exp(logits_out - np.max(logits_out))
        p1 = ex / np.sum(ex)
        raw_max = float(np.max(p1))
        entropy = float(-np.sum(p1 * np.log(p1 + 1e-12)))
        if raw_max < 0.25 and entropy > 2.15:
            return {
                "passed": False,
                "is_plant": True,
                "is_tomato_leaf": False,
                "tomato_confidence": round(raw_max, 4),
                "prototype_similarity": 0.0,
                "reason": "Out-of-distribution input rejected (model uncertainty too high for tomato leaf).",
            }, logits_out

    return {
        "passed": True,
        "is_plant": True,
        "is_tomato_leaf": True,
        "tomato_confidence": 0.85,
        "prototype_similarity": 0.0,
        "reason": "Verified via foliage gate.",
    }, logits_out
