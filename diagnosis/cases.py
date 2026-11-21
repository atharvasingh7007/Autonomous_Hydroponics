"""Case management and longitudinal plant health tracking for Hydroponics AI.

Implements the case lifecycle:
  OPEN -> WAIT -> REEVALUATE -> RESOLVED / ESCALATE / ROLLBACK / NEEDS_HUMAN

Check windows:
  - Chemistry check: 48 - 72 hours (solution stabilization)
  - Plant check: 5 - 7 days (new leaf growth)

Persists cases, observations, actions, and evaluation outcomes in SQLite.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "hydro_system.db"


def get_db(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """Open SQLite connection with row factory and foreign keys enabled."""
    target_path = db_path or DB_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Optional[Path] = None) -> None:
    """Initialize database tables for cases, observations, actions, telemetry, and device commands."""
    conn = get_db(db_path)
    with conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS cases (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                status TEXT NOT NULL,
                stage TEXT NOT NULL DEFAULT 'vegetative',
                leaf_position TEXT NOT NULL DEFAULT 'all',
                reservoir_litres REAL NOT NULL DEFAULT 100.0,
                initial_diagnosis_top TEXT,
                current_diagnosis_top TEXT,
                improving_count INTEGER NOT NULL DEFAULT 0,
                escalations INTEGER NOT NULL DEFAULT 0,
                notes TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                image_path TEXT,
                symptoms_json TEXT NOT NULL,
                diagnosis_json TEXT NOT NULL,
                sensors_json TEXT NOT NULL,
                image_quality_json TEXT NOT NULL,
                FOREIGN KEY (case_id) REFERENCES cases(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS actions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                action_type TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'PENDING_APPROVAL',
                approved_at TEXT,
                FOREIGN KEY (case_id) REFERENCES cases(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS outcomes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                evaluation_result TEXT NOT NULL,
                next_step TEXT NOT NULL,
                details_json TEXT NOT NULL,
                FOREIGN KEY (case_id) REFERENCES cases(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                device_id TEXT NOT NULL,
                ph REAL,
                tds REAL,
                water_c REAL,
                air_c REAL,
                rh REAL,
                lux REAL,
                ppfd REAL,
                dli REAL,
                raw_json TEXT
            );

            CREATE TABLE IF NOT EXISTS commands (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                command_id TEXT UNIQUE NOT NULL,
                device_id TEXT NOT NULL,
                action_type TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'PENDING',
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                dispatched_at TEXT,
                acked_at TEXT
            );

            CREATE TABLE IF NOT EXISTS dose_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id TEXT NOT NULL,
                command_id TEXT,
                timestamp TEXT NOT NULL,
                pump TEXT NOT NULL,
                volume_ml REAL NOT NULL,
                duration_ms INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'SUCCESS'
            );
            """
        )
    conn.close()


def create_case(
    stage: str = "vegetative",
    leaf_position: str = "all",
    reservoir_litres: float = 100.0,
    initial_diagnosis_top: Optional[str] = None,
    notes: str = "",
    db_path: Optional[Path] = None,
) -> str:
    """Create a new case record and return case_id."""
    init_db(db_path)
    now = datetime.now(timezone.utc).isoformat()
    # Format: case_YYYYMMDD_HHMMSS_xxxxxx
    case_id = f"case_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

    conn = get_db(db_path)
    with conn:
        conn.execute(
            """
            INSERT INTO cases (
                id, created_at, updated_at, status, stage, leaf_position,
                reservoir_litres, initial_diagnosis_top, current_diagnosis_top, notes
            ) VALUES (?, ?, ?, 'OPEN', ?, ?, ?, ?, ?, ?)
            """,
            (
                case_id,
                now,
                now,
                stage,
                leaf_position,
                reservoir_litres,
                initial_diagnosis_top,
                initial_diagnosis_top,
                notes,
            ),
        )
    conn.close()
    return case_id


def record_observation(
    case_id: str,
    symptoms: Dict[str, Any],
    diagnosis: Dict[str, Any],
    sensors: Dict[str, Any],
    image_quality: Dict[str, Any],
    image_path: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> int:
    """Record an observation entry for an existing case."""
    now = datetime.now(timezone.utc).isoformat()
    conn = get_db(db_path)
    with conn:
        cursor = conn.execute(
            """
            INSERT INTO observations (
                case_id, timestamp, image_path, symptoms_json, diagnosis_json,
                sensors_json, image_quality_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                case_id,
                now,
                image_path,
                json.dumps(symptoms),
                json.dumps(diagnosis),
                json.dumps(sensors),
                json.dumps(image_quality),
            ),
        )
        obs_id = cursor.lastrowid
        # Update case updated_at and current_diagnosis_top
        top_diag = diagnosis.get("top")
        conn.execute(
            """
            UPDATE cases
            SET updated_at = ?, current_diagnosis_top = COALESCE(?, current_diagnosis_top)
            WHERE id = ?
            """,
            (now, top_diag, case_id),
        )
    conn.close()
    return obs_id


def record_action(
    case_id: str,
    action_type: str,
    payload: Dict[str, Any],
    status: str = "PENDING_APPROVAL",
    db_path: Optional[Path] = None,
) -> int:
    """Record a proposed or dispatched action for a case."""
    now = datetime.now(timezone.utc).isoformat()
    conn = get_db(db_path)
    with conn:
        cursor = conn.execute(
            """
            INSERT INTO actions (case_id, timestamp, action_type, payload_json, status)
            VALUES (?, ?, ?, ?, ?)
            """,
            (case_id, now, action_type, json.dumps(payload), status),
        )
        action_id = cursor.lastrowid
    conn.close()
    return action_id


def get_case(case_id: str, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Retrieve full case details including history of observations, actions, and outcomes."""
    conn = get_db(db_path)
    cur = conn.cursor()
    cur.execute("SELECT * FROM cases WHERE id = ?", (case_id,))
    case_row = cur.fetchone()
    if not case_row:
        conn.close()
        return None

    case_dict = dict(case_row)

    # Observations
    cur.execute(
        "SELECT * FROM observations WHERE case_id = ? ORDER BY id ASC", (case_id,)
    )
    obs_list = []
    for r in cur.fetchall():
        obs_list.append(
            {
                "id": r["id"],
                "timestamp": r["timestamp"],
                "image_path": r["image_path"],
                "symptoms": json.loads(r["symptoms_json"]),
                "diagnosis": json.loads(r["diagnosis_json"]),
                "sensors": json.loads(r["sensors_json"]),
                "image_quality": json.loads(r["image_quality_json"]),
            }
        )
    case_dict["observations"] = obs_list

    # Actions
    cur.execute("SELECT * FROM actions WHERE case_id = ? ORDER BY id ASC", (case_id,))
    act_list = []
    for r in cur.fetchall():
        act_list.append(
            {
                "id": r["id"],
                "timestamp": r["timestamp"],
                "action_type": r["action_type"],
                "payload": json.loads(r["payload_json"]),
                "status": r["status"],
                "approved_at": r["approved_at"],
            }
        )
    case_dict["actions"] = act_list

    # Outcomes
    cur.execute("SELECT * FROM outcomes WHERE case_id = ? ORDER BY id ASC", (case_id,))
    out_list = []
    for r in cur.fetchall():
        out_list.append(
            {
                "id": r["id"],
                "timestamp": r["timestamp"],
                "evaluation_result": r["evaluation_result"],
                "next_step": r["next_step"],
                "details": json.loads(r["details_json"]),
            }
        )
    case_dict["outcomes"] = out_list

    # Check windows (48-72h chemistry, 5-7d visual)
    created_dt = datetime.fromisoformat(case_dict["created_at"])
    case_dict["check_windows"] = {
        "chemistry_check_due": (created_dt + timedelta(hours=48)).isoformat(),
        "chemistry_check_max": (created_dt + timedelta(hours=72)).isoformat(),
        "visual_check_due": (created_dt + timedelta(days=5)).isoformat(),
        "visual_check_max": (created_dt + timedelta(days=7)).isoformat(),
    }

    conn.close()
    return case_dict


def list_cases(
    status_filter: Optional[str] = None,
    limit: int = 50,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """List recent cases with optional status filtering."""
    init_db(db_path)
    conn = get_db(db_path)
    cur = conn.cursor()
    if status_filter:
        cur.execute(
            "SELECT * FROM cases WHERE status = ? ORDER BY updated_at DESC LIMIT ?",
            (status_filter, limit),
        )
    else:
        cur.execute("SELECT * FROM cases ORDER BY updated_at DESC LIMIT ?", (limit,))

    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def approve_action(
    action_id: int,
    device_id: str = "esp32_tower_01",
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Approve a proposed dosing action and queue it for the device (L1 human-in-the-loop)."""
    conn = get_db(db_path)
    cur = conn.cursor()
    cur.execute("SELECT * FROM actions WHERE id = ?", (action_id,))
    row = cur.fetchone()
    if not row:
        conn.close()
        raise ValueError(f"Action {action_id} not found.")

    act = dict(row)
    payload = json.loads(act["payload_json"])
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.isoformat()
    expires_iso = (now_dt + timedelta(minutes=10)).isoformat()
    cmd_id = f"cmd_{now_dt.strftime('%Y%m%d_%H%M%S')}_{action_id}"

    # Calculate pump timing: assumption ~1.5 ml/sec = 1500 ms per ml
    ml_dose = float(payload.get("ml_each_stock_A_and_B", 0.0))
    duration_ms = int(ml_dose * 667) if ml_dose > 0 else 5000

    cmd_payload = {
        "command_id": cmd_id,
        "action": act["action_type"],
        "pump_A_ml": ml_dose,
        "pump_B_ml": ml_dose,
        "duration_ms": duration_ms,
        "reason": payload.get("reason", "Approved nutrient adjustment"),
    }

    with conn:
        # Mark action as APPROVED
        conn.execute(
            "UPDATE actions SET status = 'APPROVED', approved_at = ? WHERE id = ?",
            (now_iso, action_id),
        )
        # Queue command for device polling
        conn.execute(
            """
            INSERT INTO commands (
                command_id, device_id, action_type, payload_json, status,
                created_at, expires_at
            ) VALUES (?, ?, ?, ?, 'PENDING', ?, ?)
            """,
            (
                cmd_id,
                device_id,
                act["action_type"],
                json.dumps(cmd_payload),
                now_iso,
                expires_iso,
            ),
        )
        # Advance case status to WAIT (waiting for chemistry stabilization)
        conn.execute(
            "UPDATE cases SET status = 'WAIT', updated_at = ? WHERE id = ?",
            (now_iso, act["case_id"]),
        )

    conn.close()
    return {"command_id": cmd_id, "status": "APPROVED", "payload": cmd_payload}


def reevaluate_case(
    case_id: str,
    symptoms: Dict[str, Any],
    diagnosis: Dict[str, Any],
    sensors: Dict[str, Any],
    image_quality: Dict[str, Any],
    image_path: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Re-evaluate an existing case with follow-up observation."""
    from diagnosis.nutrient_engine import evaluate_followup, next_step

    case = get_case(case_id, db_path)
    if not case:
        raise ValueError(f"Case {case_id} not found.")

    obs_list = case.get("observations", [])
    if not obs_list:
        # First observation
        record_observation(case_id, symptoms, diagnosis, sensors, image_quality, image_path, db_path)
        return {"status": "OPEN", "outcome": "initial_observation", "next_step": "WAIT_FOR_CHEMISTRY"}

    prev_obs = obs_list[-1]
    prev_sym = prev_obs.get("symptoms", {})
    prev_sensors = prev_obs.get("sensors", {})
    prev_time = datetime.fromisoformat(prev_obs["timestamp"])
    now_dt = datetime.now(timezone.utc)
    hours_since = max(0.0, (now_dt - prev_time).total_seconds() / 3600.0)

    before_state = {
        "affected_fraction": float(prev_sym.get("affected_fraction", 0.0)),
        "tds": float(prev_sensors.get("tds", 750.0)),
        "ph": float(prev_sensors.get("ph", 6.0)),
        "image_ok": True,
    }

    after_state = {
        "affected_fraction": float(symptoms.get("affected_fraction", 0.0)),
        "tds": float(sensors.get("tds", 750.0)),
        "ph": float(sensors.get("ph", 6.0)),
        "image_ok": bool(image_quality.get("passed", True)),
    }

    outcome = evaluate_followup(before_state, after_state, stage=case["stage"])

    case_context = {
        "escalations": int(case.get("escalations", 0)),
        "improving_count": int(case.get("improving_count", 0)),
        "hours_since_action": hours_since,
    }
    recommended_step = next_step(outcome, case_context)

    # Record follow-up observation
    record_observation(case_id, symptoms, diagnosis, sensors, image_quality, image_path, db_path)

    # Update case counters & status
    new_improving = case["improving_count"] + (1 if outcome == "improving" else 0)
    new_escalations = case["escalations"] + (1 if recommended_step == "ESCALATE_ONE_STEP" else 0)

    if recommended_step == "RESOLVED":
        new_status = "RESOLVED"
    elif "ROLLBACK" in recommended_step or "CALL_HUMAN" in recommended_step:
        new_status = "NEEDS_HUMAN"
    elif recommended_step == "ESCALATE_ONE_STEP":
        new_status = "ESCALATE"
    elif recommended_step in ("REDOSE_WITHIN_CAPS", "RETAKE_PHOTO"):
        new_status = "REEVALUATE"
    else:
        new_status = "WAIT"

    now_iso = now_dt.isoformat()
    conn = get_db(db_path)
    with conn:
        conn.execute(
            """
            INSERT INTO outcomes (case_id, timestamp, evaluation_result, next_step, details_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                case_id,
                now_iso,
                outcome,
                recommended_step,
                json.dumps(
                    {
                        "hours_since_last": round(hours_since, 1),
                        "before": before_state,
                        "after": after_state,
                    }
                ),
            ),
        )
        conn.execute(
            """
            UPDATE cases
            SET status = ?, improving_count = ?, escalations = ?, updated_at = ?
            WHERE id = ?
            """,
            (new_status, new_improving, new_escalations, now_iso, case_id),
        )
    conn.close()

    return {
        "case_id": case_id,
        "status": new_status,
        "outcome": outcome,
        "next_step": recommended_step,
        "hours_since_last": round(hours_since, 1),
    }

