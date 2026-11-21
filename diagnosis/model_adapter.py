"""Vision model adapter for Hydroponics AI nutrient diagnosis engine.

Adapts raw model output probabilities across the canonical 12 classes:
  - 10 Disease/Pest classes: Bacterial_spot, Early_blight, Late_blight, Leaf_Mold,
    Septoria_leaf_spot, Spider_mites, Target_Spot, Yellow_Leaf_Curl_Virus,
    Mosaic_virus, Leaf_Miner
  - 1 Nutrient deficiency class: Magnesium_Deficiency
  - 1 Healthy class: healthy

Produces the exact image evidence schema expected by nutrient_engine.diagnose():
  {
      "p_mg": float,
      "p_healthy": float,
      "p_disease": float,
      "disease_name": str,
      "top3": [
          {"class": str, "prob": float}, ...
      ],
      "raw_probabilities": {str: float}
  }

Also computes mg_training_prior and healthy_training_prior from train_distribution.json
and writes config/priors.toml.
"""
from __future__ import annotations

import json
from pathlib import Path
import warnings
from typing import Any, Dict, List, Optional, Union

import numpy as np

# Canonical taxonomy groupings
HEALTHY_CLASS = "healthy"
MG_DEFICIENCY_CLASS = "Magnesium_Deficiency"

DISEASE_CLASSES = [
    "Bacterial_spot",
    "Early_blight",
    "Late_blight",
    "Leaf_Mold",
    "Septoria_leaf_spot",
    "Spider_mites",
    "Target_Spot",
    "Yellow_Leaf_Curl_Virus",
    "Mosaic_virus",
    "Leaf_Miner",
]

UNIFIED_12_CLASSES = sorted(DISEASE_CLASSES + [MG_DEFICIENCY_CLASS, HEALTHY_CLASS])

# Alias map for handling PlantVillage prefixes if encountered
ALIAS_MAP = {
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


def _normalize_class_name(name: str) -> str:
    """Map legacy/PlantVillage names to canonical taxonomy."""
    return ALIAS_MAP.get(name, name)


def adapt_vision_prediction(
    predictions: Union[Dict[str, float], List[float], np.ndarray],
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Convert model output into diagnosis engine image evidence.

    Args:
        predictions: Dict mapping class names to probabilities, or array/list of probabilities.
        class_names: List of class names corresponding to array/list predictions (optional if predictions is a dict).

    Returns:
        Dict with keys: p_mg, p_healthy, p_disease, disease_name, top3, raw_probabilities
    """
    prob_dict: Dict[str, float] = {}

    if isinstance(predictions, dict):
        prob_dict = {_normalize_class_name(k): float(v) for k, v in predictions.items()}
    elif isinstance(predictions, (list, np.ndarray)):
        arr = np.asarray(predictions, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.flatten()

        # If values look like raw logits (sum not close to 1.0 or contains negatives), apply softmax
        if np.any(arr < 0) or abs(float(np.sum(arr)) - 1.0) > 0.1:
            ex = np.exp(arr - np.max(arr))
            arr = ex / np.sum(ex)

        if class_names is None:
            if len(arr) == 12:
                class_names = UNIFIED_12_CLASSES
            else:
                raise ValueError(
                    f"class_names must be provided when predictions has length {len(arr)} (expected 12)"
                )

        if len(class_names) != len(arr):
            raise ValueError(
                f"Mismatch: len(class_names)={len(class_names)} vs len(predictions)={len(arr)}"
            )

        for name, val in zip(class_names, arr):
            prob_dict[_normalize_class_name(name)] = float(val)
    else:
        raise TypeError(f"Unsupported prediction type: {type(predictions)}")

    # Extract target quantities
    p_healthy = float(prob_dict.get(HEALTHY_CLASS, 0.0))
    p_mg = float(prob_dict.get(MG_DEFICIENCY_CLASS, 0.0))

    # Calculate disease sum across all disease classes
    p_disease = float(sum(prob_dict.get(d, 0.0) for d in DISEASE_CLASSES))

    # Top disease class among diseases
    disease_probs = {d: prob_dict.get(d, 0.0) for d in DISEASE_CLASSES if d in prob_dict}
    if disease_probs and max(disease_probs.values()) > 0:
        top_disease_name = max(disease_probs, key=disease_probs.get)
    else:
        top_disease_name = None

    # Top 3 overall classes
    sorted_classes = sorted(prob_dict.items(), key=lambda kv: kv[1], reverse=True)
    top3 = [{"class": c, "prob": round(float(p), 4)} for c, p in sorted_classes[:3]]

    return {
        "p_mg": p_mg,
        "p_healthy": p_healthy,
        "p_disease": p_disease,
        "disease_name": top_disease_name,
        "top3": top3,
        "raw_probabilities": prob_dict,
    }


def compute_priors_from_distribution(
    train_dist_path: Union[str, Path],
) -> Dict[str, Any]:
    """Compute empirical priors from train_distribution.json (or dataset_summary.json)."""
    p = Path(train_dist_path)
    if not p.exists():
        raise FileNotFoundError(f"Training distribution file not found: {p}")

    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)

    # If from train_distribution.json
    if "raw_counts" in data:
        counts = data["raw_counts"]
        total = float(data.get("total_train_samples", sum(counts.values())))
        mg_prior = float(counts.get(MG_DEFICIENCY_CLASS, 0)) / total
        healthy_prior = float(counts.get(HEALTHY_CLASS, 0)) / total
    # If from dataset_summary.json
    elif "class_counts" in data:
        # 70% train split
        cc = data["class_counts"]
        train_counts = {c: int(round(cc[c]["total"] * 0.70)) for c in cc}
        total = float(sum(train_counts.values()))
        mg_prior = float(train_counts.get(MG_DEFICIENCY_CLASS, 0)) / total
        healthy_prior = float(train_counts.get(HEALTHY_CLASS, 0)) / total
    else:
        raise ValueError(f"Unrecognized distribution JSON schema in {p}")

    return {
        "mg_training_prior": float(mg_prior),
        "healthy_training_prior": float(healthy_prior),
        "total_train_samples": int(total),
        "source_file": str(p),
    }


def save_priors_toml(
    priors: Dict[str, Any],
    out_path: Union[str, Path] = "config/priors.toml",
) -> Path:
    """Write priors configuration to config/priors.toml."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    src = str(priors.get("source_file", "")).replace("\\", "/")
    toml_content = (
        "# Auto-generated by diagnosis/model_adapter.py from empirical training distribution\n"
        "[meta]\n"
        f"mg_training_prior = {priors['mg_training_prior']:.6f}\n"
        f"healthy_training_prior = {priors['healthy_training_prior']:.6f}\n"
        f"total_train_samples = {priors.get('total_train_samples', 0)}\n"
        f"source_file = \"{src}\"\n"
    )

    out.write_text(toml_content, encoding="utf-8")
    return out


def load_priors(priors_path: Optional[Union[str, Path]] = None) -> Optional[Dict[str, float]]:
    """Load empirical training priors from config/priors.toml.

    If file does not exist, issues a warning and returns None (triggering fallback).
    """
    import tomllib

    target = None
    if priors_path is not None:
        p = Path(priors_path)
        if p.exists():
            target = p
    else:
        candidates = [
            Path("config/priors.toml"),
            Path(__file__).parent.parent / "config" / "priors.toml",
        ]
        for c in candidates:
            if c.exists():
                target = c
                break

    if target is None:
        warnings.warn(
            "config/priors.toml not found; falling back to hand-typed priors in knowledge_base.toml",
            UserWarning,
            stacklevel=2,
        )
        return None

    try:
        with open(target, "rb") as f:
            data = tomllib.load(f)
        meta = data.get("meta", {})
        return {
            "mg_training_prior": float(meta["mg_training_prior"]),
            "healthy_training_prior": float(meta["healthy_training_prior"]),
        }
    except Exception as exc:
        warnings.warn(
            f"Failed to load config/priors.toml ({exc}); falling back to hand-typed priors in knowledge_base.toml",
            UserWarning,
            stacklevel=2,
        )
        return None
