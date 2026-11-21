"""Unit tests for diagnosis/model_adapter.py and nutrient engine integration."""
import os
from pathlib import Path
import tempfile
import warnings
import pytest
import numpy as np

from diagnosis.model_adapter import (
    adapt_vision_prediction,
    compute_priors_from_distribution,
    save_priors_toml,
    load_priors,
    UNIFIED_12_CLASSES,
    DISEASE_CLASSES,
)
from diagnosis.nutrient_engine import load_kb, diagnose, plan_action


@pytest.fixture
def sample_dict_predictions():
    # 12 classes with sum = 1.0
    return {
        "Bacterial_spot": 0.05,
        "Early_blight": 0.02,
        "Late_blight": 0.50,
        "Leaf_Mold": 0.01,
        "Septoria_leaf_spot": 0.02,
        "Spider_mites": 0.05,
        "Target_Spot": 0.05,
        "Yellow_Leaf_Curl_Virus": 0.05,
        "Mosaic_virus": 0.01,
        "Leaf_Miner": 0.04,
        "Magnesium_Deficiency": 0.10,
        "healthy": 0.10,
    }


def test_adapt_vision_prediction_from_dict(sample_dict_predictions):
    evidence = adapt_vision_prediction(sample_dict_predictions)

    assert evidence["p_mg"] == 0.10
    assert evidence["p_healthy"] == 0.10
    assert abs(evidence["p_disease"] - 0.80) < 1e-5
    assert evidence["disease_name"] == "Late_blight"

    assert len(evidence["top3"]) == 3
    assert evidence["top3"][0]["class"] == "Late_blight"
    assert evidence["top3"][0]["prob"] == 0.50
    assert evidence["top3"][1]["class"] in ("Magnesium_Deficiency", "healthy")


def test_adapt_vision_prediction_from_array(sample_dict_predictions):
    classes = UNIFIED_12_CLASSES
    probs = [sample_dict_predictions[c] for c in classes]

    evidence = adapt_vision_prediction(np.array(probs), class_names=classes)

    assert abs(evidence["p_mg"] - 0.10) < 1e-5
    assert abs(evidence["p_healthy"] - 0.10) < 1e-5
    assert abs(evidence["p_disease"] - 0.80) < 1e-5
    assert evidence["disease_name"] == "Late_blight"


def test_adapt_vision_prediction_logits_auto_softmax():
    # Raw unnormalized logits
    logits = [2.0, 1.0, 8.0, 0.5, 0.2, 0.1, 0.0, -1.0, -2.0, 0.0, 3.0, 1.5]
    evidence = adapt_vision_prediction(logits, class_names=UNIFIED_12_CLASSES)

    assert 0.0 <= evidence["p_mg"] <= 1.0
    assert 0.0 <= evidence["p_healthy"] <= 1.0
    assert 0.0 <= evidence["p_disease"] <= 1.0
    assert abs((evidence["p_mg"] + evidence["p_healthy"] + evidence["p_disease"]) - 1.0) < 1e-4
    assert len(evidence["top3"]) == 3


def test_adapt_vision_prediction_legacy_pv_names():
    legacy_dict = {
        "Tomato___Late_blight": 0.70,
        "Tomato___Bacterial_spot": 0.10,
        "Tomato___healthy": 0.20,
    }
    evidence = adapt_vision_prediction(legacy_dict)

    assert evidence["p_healthy"] == 0.20
    assert abs(evidence["p_disease"] - 0.80) < 1e-5
    assert evidence["disease_name"] == "Late_blight"


def test_compute_and_save_priors():
    with tempfile.TemporaryDirectory() as tmpdir:
        dist_json = Path(tmpdir) / "train_distribution.json"
        dist_json.write_text(
            '{"raw_counts": {"Magnesium_Deficiency": 500, "healthy": 1500, "Late_blight": 8000}, "total_train_samples": 10000}'
        )

        priors = compute_priors_from_distribution(dist_json)
        assert abs(priors["mg_training_prior"] - 0.05) < 1e-5
        assert abs(priors["healthy_training_prior"] - 0.15) < 1e-5
        assert priors["total_train_samples"] == 10000

        priors_toml = Path(tmpdir) / "priors.toml"
        save_priors_toml(priors, priors_toml)
        assert priors_toml.exists()

        loaded = load_priors(priors_toml)
        assert loaded is not None
        assert abs(loaded["mg_training_prior"] - 0.05) < 1e-5
        assert abs(loaded["healthy_training_prior"] - 0.15) < 1e-5


def test_load_priors_missing_fallback_warning():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = load_priors(Path("non_existent_dir_12345/priors.toml"))
        assert res is None
        assert len(w) == 1
        assert "config/priors.toml not found" in str(w[0].message)


def test_nutrient_engine_with_adapted_vision_evidence():
    kb = load_kb()

    # Case 1: Healthy image with slight chlorosis symptoms
    pred_healthy = {
        "healthy": 0.92,
        "Magnesium_Deficiency": 0.02,
        "Late_blight": 0.06,
    }
    ev_img = adapt_vision_prediction(pred_healthy)

    ev = {
        "image": ev_img,
        "symptoms": {"uniform_yellow": 0.1, "affected_fraction": 0.02},
        "position": "unknown",
        "sensors": {"ph": 6.0, "tds": 750, "water_c": 22, "rh": 65},
        "stage": "vegetative",
    }
    diag = diagnose(ev, kb)
    assert diag["top"] == "healthy"
    assert diag["probability_pct"]["healthy"] > 50.0

    # Case 2: Disease dominance triggers disease action
    pred_disease = {
        "Late_blight": 0.85,
        "Bacterial_spot": 0.10,
        "healthy": 0.05,
    }
    ev_disease = adapt_vision_prediction(pred_disease)
    ev_d = {
        "image": ev_disease,
        "symptoms": {"affected_fraction": 0.3},
        "position": "old",
        "sensors": {"ph": 6.0, "tds": 750},
        "stage": "vegetative",
    }
    diag_d = diagnose(ev_d, kb)
    plan_d = plan_action(diag_d, ev_d["sensors"], "vegetative", 25, kb)
    assert any(a["type"] == "INSPECT_DISEASE" for a in plan_d["actions"])
    assert plan_d["hold_nutrient_change"] is True
