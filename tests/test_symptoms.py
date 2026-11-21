"""Tests for vision symptom extraction and image quality gating."""
import numpy as np
from PIL import Image
import pytest

from vision.symptoms import check_image_quality, extract_symptoms


def test_quality_sharp_leaf():
    # Synthetic green leaf image
    arr = np.zeros((100, 100, 3), dtype=np.uint8)
    arr[20:80, 20:80] = [40, 160, 40]  # green square
    # Add high contrast edges for sharpness
    arr[30:70, 30:70] = [30, 200, 30]
    img = Image.fromarray(arr)

    q = check_image_quality(img)
    assert q["passed"] is True
    assert q["blur_score"] > 40.0
    assert q["leaf_present_ratio"] > 0.10
    assert q["warnings"] == []


def test_quality_blurry_image():
    # Pure constant gray image -> no edges -> blur score ~ 0
    arr = np.full((100, 100, 3), 120, dtype=np.uint8)
    img = Image.fromarray(arr)

    q = check_image_quality(img)
    assert q["passed"] is False
    assert any("blurry" in w.lower() for w in q["warnings"])


def test_quality_dark_image():
    # Very dark image
    arr = np.full((100, 100, 3), 10, dtype=np.uint8)
    img = Image.fromarray(arr)

    q = check_image_quality(img)
    assert q["passed"] is False
    assert any("dark" in w.lower() or "underexposed" in w.lower() for w in q["warnings"])


def test_quality_no_leaf():
    # Pure white background (paper or wall)
    arr = np.full((100, 100, 3), 250, dtype=np.uint8)
    img = Image.fromarray(arr)

    q = check_image_quality(img)
    assert q["passed"] is False
    assert any("leaf" in w.lower() for w in q["warnings"])


def test_extract_symptoms_healthy_green():
    # Healthy green leaf
    arr = np.zeros((100, 100, 3), dtype=np.uint8)
    arr[20:80, 20:80] = [30, 180, 40]  # vibrant green
    img = Image.fromarray(arr)

    sym = extract_symptoms(img)
    assert 0.0 <= sym["uniform_yellow"] <= 0.15
    assert 0.0 <= sym["interveinal"] <= 0.15
    assert 0.0 <= sym["marginal_scorch"] <= 0.10
    assert 0.0 <= sym["purple"] <= 0.10
    assert 0.0 <= sym["affected_fraction"] <= 0.10


def test_extract_symptoms_chlorosis_yellow():
    # Yellow chlorotic leaf
    arr = np.zeros((100, 100, 3), dtype=np.uint8)
    arr[20:80, 20:80] = [210, 200, 30]  # yellow chlorosis
    img = Image.fromarray(arr)

    sym = extract_symptoms(img)
    assert sym["affected_fraction"] > 0.4
    assert sym["uniform_yellow"] > 0.3
