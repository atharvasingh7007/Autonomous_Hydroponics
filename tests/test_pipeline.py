"""Tests for the end-to-end perception, diagnosis, and planning pipeline with real ONNX model."""
from pathlib import Path
from PIL import Image
import pytest

from api.pipeline import predict_vision, run_pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
TEST_DIR = BASE_DIR / "data" / "unified12" / "test"


def test_predict_vision_real_onnx():
    # Load healthy sample
    healthy_files = list((TEST_DIR / "healthy").glob("*.JPG")) + list((TEST_DIR / "healthy").glob("*.jpg"))
    if not healthy_files:
        pytest.skip("No healthy test images found (dataset not downloaded; run data/prepare.py)")
    assert len(healthy_files) > 0, "No healthy test images found"

    img = Image.open(healthy_files[0])
    probs, is_onnx = predict_vision(img)

    assert is_onnx is True, "Failed to use real ONNX model"
    assert len(probs) == 12
    assert abs(sum(probs.values()) - 1.0) < 0.05
    assert "healthy" in probs
    assert "Magnesium_Deficiency" in probs


def test_pipeline_on_healthy_leaf():
    healthy_files = list((TEST_DIR / "healthy").glob("*.JPG")) + list((TEST_DIR / "healthy").glob("*.jpg"))
    if not healthy_files:
        pytest.skip("No healthy test images found (dataset not downloaded; run data/prepare.py)")
    img = Image.open(healthy_files[0])

    report = run_pipeline(
        img=img,
        leaf_position="all",
        stage="vegetative",
        sensors_override={"ph": 6.0, "tds": 750.0, "water_c": 21.0, "lux": 28000.0},
    )

    assert report.version == "v1"
    assert report.image_quality.passed is True
    assert report.provenance.model_id == "exp3_unified12"
    assert report.provenance.calibrated is True
    assert report.disease.is_disease is False
    assert report.nutrient.top == "healthy"
    assert report.environment.sensors["ph"].status == "ok"
    assert report.environment.sensors["tds"].status == "ok"
    assert report.action.requires_approval is True


def test_pipeline_on_mg_deficiency():
    mg_files = list((TEST_DIR / "Magnesium_Deficiency").glob("*.jpg"))
    if not mg_files:
        pytest.skip("No Mg deficiency test images found (dataset not downloaded; run data/prepare.py)")
    assert len(mg_files) > 0, "No Mg deficiency test images found"
    img = Image.open(mg_files[0])

    report = run_pipeline(
        img=img,
        leaf_position="old",
        stage="vegetative",
        sensors_override={"ph": 6.1, "tds": 500.0, "water_c": 21.0},
    )

    assert report.version == "v1"
    assert report.disease.top3[0].classification == "Magnesium_Deficiency"
    assert report.nutrient.top == "Mg"
    assert any("Mg" in r for r in report.nutrient.reasons)
    # Raising strength should be planned since TDS is 500 (below target 750)
    assert any(a.type == "RAISE_STRENGTH" for a in report.action.actions)


def test_pipeline_on_late_blight_holds_dosing():
    lb_files = list((TEST_DIR / "Late_blight").glob("*.jpg")) + list((TEST_DIR / "Late_blight").glob("*.JPG"))
    if not lb_files:
        pytest.skip("No Late blight test images found (dataset not downloaded; run data/prepare.py)")
    assert len(lb_files) > 0, "No Late blight test images found"
    img = Image.open(lb_files[0])

    report = run_pipeline(
        img=img,
        leaf_position="all",
        stage="flowering_fruiting",
        sensors_override={"ph": 6.0, "tds": 600.0},
    )

    assert report.version == "v1"
    assert report.disease.is_disease is True
    assert report.disease.name == "Late_blight"
    assert len(report.disease.cure_steps) >= 3
    # Disease priority holds nutrient dosing
    assert report.action.hold_nutrient_change is True
    assert any(a.type == "INSPECT_DISEASE" for a in report.action.actions)
