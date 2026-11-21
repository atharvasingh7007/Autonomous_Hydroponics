"""Tests for FastAPI endpoints, request validation, upload limits, and case management."""
import io
import json
from pathlib import Path
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from api.main import app

client = TestClient(app)
BASE_DIR = Path(__file__).resolve().parent.parent


def test_health_endpoint():
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert "active_model" in data
    assert data["calibrated"] is True


def test_samples_endpoints():
    res = client.get("/api/samples")
    assert res.status_code == 200
    samples = res.json()
    assert len(samples) > 0
    first = samples[0]

    # Test sample image fetch
    img_res = client.get(f"/api/samples/{first['id']}/image")
    assert img_res.status_code == 200
    assert "image" in img_res.headers.get("content-type", "")

    # Test analyze sample
    analyze_res = client.post(f"/api/analyze-sample/{first['id']}")
    assert analyze_res.status_code == 200
    rep = analyze_res.json()
    assert rep["version"] == "v1"
    assert "nutrient" in rep
    assert "disease" in rep


def test_upload_analyze_endpoint():
    # Create small valid test image
    img = Image.new("RGB", (224, 224), color=(30, 180, 40))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)

    res = client.post(
        "/api/analyze",
        files={"file": ("leaf.jpg", buf, "image/jpeg")},
        data={"stage": "vegetative", "leaf_position": "all", "reservoir_litres": "100.0"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["version"] == "v1"
    assert data["case"]["status"] == "OPEN"


def test_upload_invalid_file_rejected():
    # Upload text file instead of image
    buf = io.BytesIO(b"This is not a valid JPEG/PNG image.")
    res = client.post(
        "/api/analyze",
        files={"file": ("fake.jpg", buf, "image/jpeg")},
    )
    assert res.status_code == 400


def test_model_report_endpoint():
    res = client.get("/api/model-report")
    assert res.status_code == 200
    data = res.json()
    assert "markdown" in data
    assert "artifacts" in data
    assert "metrics" in data
    assert data["metrics"]["exp3_test_acc"] > 90.0


def test_cases_flow():
    # 1. Create a case via analyze
    img = Image.new("RGB", (224, 224), color=(30, 180, 40))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)

    res = client.post(
        "/api/analyze",
        files={"file": ("leaf.jpg", buf, "image/jpeg")},
    )
    rep = res.json()
    case_id = rep["case"]["id"]

    # 2. Get case
    case_res = client.get(f"/api/cases/{case_id}")
    assert case_res.status_code == 200
    c = case_res.json()
    assert c["id"] == case_id

    # 3. List cases
    list_res = client.get("/api/cases")
    assert list_res.status_code == 200
    assert any(item["id"] == case_id for item in list_res.json())

    # 4. If action proposed, test approval
    actions = rep["action"]["actions"]
    if actions and actions[0].get("action_id"):
        act_id = actions[0]["action_id"]
        app_res = client.post(f"/api/cases/{case_id}/approve-action/{act_id}")
        assert app_res.status_code == 200
        assert app_res.json()["status"] == "APPROVED"
