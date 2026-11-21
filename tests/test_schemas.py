"""Tests validating Pydantic schemas against Report v1 specification and IoT payloads."""
import pytest

from api.schemas import (
    AckPayload,
    CommandPayload,
    DoseEventPayload,
    ReportV1,
    TelemetryPayload,
)


def test_telemetry_payload_valid():
    payload = TelemetryPayload(
        device_id="esp32_tower_01",
        timestamp="2026-11-21T12:00:00Z",
        ph=6.05,
        tds=748.0,
        water_c=21.2,
        air_c=23.5,
        rh=61.0,
        lux=28500.0,
        battery_v=12.4,
    )
    assert payload.ph == 6.05
    assert payload.tds == 748.0


def test_telemetry_payload_out_of_range():
    with pytest.raises(Exception):
        TelemetryPayload(
            device_id="esp32_tower_01",
            timestamp="2026-11-21T12:00:00Z",
            ph=18.5,  # Invalid pH > 14
            tds=750.0,
            water_c=20.0,
            air_c=20.0,
            rh=50.0,
        )


def test_command_payload():
    cmd = CommandPayload(
        command_id="cmd_001",
        action="RAISE_STRENGTH",
        pump_A_ml=50.0,
        pump_B_ml=50.0,
        duration_ms=4000,
        reason="Test dose",
    )
    assert cmd.command_id == "cmd_001"
    assert cmd.pump_A_ml == 50.0


def test_report_v1_validation():
    # Valid report dictionary
    rep_dict = {
        "version": "v1",
        "image_quality": {
            "passed": True,
            "blur_score": 140.0,
            "brightness": 128.0,
            "contrast": 35.0,
            "leaf_present_ratio": 0.45,
            "warnings": [],
        },
        "disease": {
            "name": None,
            "confidence": 0.05,
            "is_disease": False,
            "top3": [
                {"class": "healthy", "prob": 0.95},
                {"class": "Early_blight", "prob": 0.03},
                {"class": "Leaf_Mold", "prob": 0.02},
            ],
            "cure_steps": [],
            "source_url": None,
            "disclaimer": "DRAFT: Educational only.",
        },
        "nutrient": {
            "probability_pct": {"healthy": 85.0, "N": 5.0, "Mg": 5.0},
            "top": "healthy",
            "runner_up": "Mg",
            "confidence": "high",
            "reasons": ["image:healthy"],
            "severity": {"tier": "mild", "affected_fraction": 0.02, "index_0_100": 4},
            "strength_gap_pct": 0.0,
            "estimate_label": "ESTIMATE from an assumption-based model",
        },
        "environment": {
            "sensors": {
                "ph": {"value": 6.0, "status": "ok", "target_range": "5.5 - 6.5", "unit": "pH"},
                "tds": {"value": 750.0, "status": "ok", "target_range": "650 - 850", "unit": "ppm"},
            },
            "ppfd": 500.0,
            "dli": 28.8,
            "rules_fired": [],
        },
        "action": {
            "actions": [
                {
                    "type": "MONITOR",
                    "note": "Plant healthy. Maintain schedule.",
                    "status": "PENDING_APPROVAL",
                }
            ],
            "hold_nutrient_change": False,
            "recheck_hours": 48,
            "plant_recheck_hours": 120,
            "requires_approval": True,
        },
        "case": {
            "id": "case_test_001",
            "status": "OPEN",
            "check_windows": {
                "chemistry_hours_min": 48,
                "chemistry_hours_max": 72,
                "visual_days_min": 5,
                "visual_days_max": 7,
            },
        },
        "provenance": {
            "model_id": "exp3_unified12",
            "version": "1.0.0",
            "onnx_path": "results/exp3_unified12/vision.onnx",
            "temperature": 0.3642,
            "calibrated": True,
            "timestamp": "2026-11-21T12:00:00Z",
        },
        "limits": {
            "assumptions": ["Vision model estimates surface symptoms."],
            "cannot_replace_lab": "Does not replace ICP-OES.",
            "warnings": [],
        },
    }

    report = ReportV1(**rep_dict)
    assert report.version == "v1"
    assert report.nutrient.top == "healthy"
    assert report.action.requires_approval is True
