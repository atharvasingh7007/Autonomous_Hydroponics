"""Tests for case lifecycle, observation recording, action approval, and re-check evaluation."""
from pathlib import Path
import pytest

from diagnosis.cases import (
    approve_action,
    create_case,
    get_case,
    init_db,
    list_cases,
    record_action,
    record_observation,
    reevaluate_case,
)


@pytest.fixture
def temp_db(tmp_path):
    db_file = tmp_path / "test_hydro.db"
    init_db(db_file)
    return db_file


def test_create_and_get_case(temp_db):
    cid = create_case(
        stage="vegetative",
        leaf_position="old",
        reservoir_litres=120.0,
        initial_diagnosis_top="Mg",
        notes="Evaluator test case",
        db_path=temp_db,
    )
    assert cid.startswith("case_")

    c = get_case(cid, db_path=temp_db)
    assert c is not None
    assert c["id"] == cid
    assert c["status"] == "OPEN"
    assert c["stage"] == "vegetative"
    assert c["leaf_position"] == "old"
    assert c["reservoir_litres"] == 120.0
    assert c["initial_diagnosis_top"] == "Mg"
    assert "chemistry_check_due" in c["check_windows"]


def test_record_observation_and_action(temp_db):
    cid = create_case(stage="vegetative", db_path=temp_db)

    obs_id = record_observation(
        case_id=cid,
        symptoms={"affected_fraction": 0.25, "uniform_yellow": 0.4},
        diagnosis={"top": "Mg", "confidence": "high"},
        sensors={"tds": 500.0, "ph": 6.1},
        image_quality={"passed": True, "blur_score": 120.0},
        db_path=temp_db,
    )
    assert obs_id > 0

    act_id = record_action(
        case_id=cid,
        action_type="RAISE_STRENGTH",
        payload={"delta_ppm": 80.0, "ml_each_stock_A_and_B": 79.2},
        db_path=temp_db,
    )
    assert act_id > 0

    c = get_case(cid, db_path=temp_db)
    assert len(c["observations"]) == 1
    assert len(c["actions"]) == 1
    assert c["actions"][0]["status"] == "PENDING_APPROVAL"


def test_approve_action_queues_command(temp_db):
    cid = create_case(stage="vegetative", db_path=temp_db)
    act_id = record_action(
        case_id=cid,
        action_type="RAISE_STRENGTH",
        payload={"delta_ppm": 80.0, "ml_each_stock_A_and_B": 79.2},
        db_path=temp_db,
    )

    result = approve_action(action_id=act_id, db_path=temp_db)
    assert result["status"] == "APPROVED"
    assert "command_id" in result
    assert result["payload"]["pump_A_ml"] == 79.2

    c = get_case(cid, db_path=temp_db)
    assert c["status"] == "WAIT"  # Transitions to WAIT for chemistry stabilization
    assert c["actions"][0]["status"] == "APPROVED"


def test_reevaluate_case_improving(temp_db):
    cid = create_case(stage="vegetative", db_path=temp_db)

    # Initial observation: high affected fraction, low TDS
    record_observation(
        case_id=cid,
        symptoms={"affected_fraction": 0.50},
        diagnosis={"top": "Mg"},
        sensors={"tds": 500.0, "ph": 6.0},
        image_quality={"passed": True},
        db_path=temp_db,
    )

    # Follow-up observation: chemistry reached target (750), affected fraction decreased
    res = reevaluate_case(
        case_id=cid,
        symptoms={"affected_fraction": 0.20},  # dropped by 0.30 -> improving!
        diagnosis={"top": "healthy"},
        sensors={"tds": 750.0, "ph": 6.0},
        image_quality={"passed": True},
        db_path=temp_db,
    )
    assert res["outcome"] == "improving"
    assert res["status"] in ("WAIT", "RESOLVED")

    c = get_case(cid, db_path=temp_db)
    assert len(c["observations"]) == 2
    assert len(c["outcomes"]) == 1
    assert c["improving_count"] == 1
