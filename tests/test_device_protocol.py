"""Tests for IoT device protocol: auth, telemetry ingestion, command polling, dispatch, ack, dose-events, expiry, and idempotency."""
from datetime import datetime, timedelta, timezone
from fastapi.testclient import TestClient
import pytest

from api.main import app, DEVICE_API_KEY
from diagnosis.cases import get_db

client = TestClient(app)


def test_device_auth_required():
    # Without header -> 401
    res = client.post("/api/device/telemetry", json={"ph": 6.0, "tds": 750})
    assert res.status_code == 401

    # With bad header -> 401
    res = client.post(
        "/api/device/telemetry",
        json={"ph": 6.0, "tds": 750},
        headers={"X-Device-Key": "incorrect_key"},
    )
    assert res.status_code == 401

    # With correct header -> 200
    res = client.post(
        "/api/device/telemetry",
        json={
            "device_id": "esp32_tower_01",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "ph": 6.05,
            "tds": 752.0,
            "water_c": 21.5,
            "air_c": 23.2,
            "rh": 60.5,
            "lux": 28000.0,
        },
        headers={"X-Device-Key": DEVICE_API_KEY},
    )
    assert res.status_code == 200
    assert res.json()["status"] == "OK"


def test_command_queue_and_dispatch():
    # 1. Insert a pending command directly into DB
    conn = get_db()
    cmd_id = f"cmd_test_{int(datetime.now(timezone.utc).timestamp())}"
    now_iso = datetime.now(timezone.utc).isoformat()
    exp_iso = (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat()
    with conn:
        conn.execute(
            """
            INSERT INTO commands (command_id, device_id, action_type, payload_json, status, created_at, expires_at)
            VALUES (?, 'esp32_tower_01', 'RAISE_STRENGTH', '{"pump_A_ml": 45.0, "pump_B_ml": 45.0}', 'PENDING', ?, ?)
            """,
            (cmd_id, now_iso, exp_iso),
        )
    conn.close()

    # 2. Poll commands via device API
    res = client.get("/api/device/commands", headers={"X-Device-Key": DEVICE_API_KEY})
    assert res.status_code == 200
    cmds = res.json()["commands"]
    matched = [c for c in cmds if c["command_id"] == cmd_id]
    assert len(matched) == 1
    assert matched[0]["action"] == "RAISE_STRENGTH"

    # 3. Verify status in DB changed to DISPATCHED
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT status FROM commands WHERE command_id = ?", (cmd_id,))
    row = cur.fetchone()
    assert row["status"] == "DISPATCHED"

    # 4. Device sends ACK
    ack_res = client.post(
        "/api/device/ack",
        json={
            "command_id": cmd_id,
            "device_id": "esp32_tower_01",
            "status": "OK",
            "duration_ms": 3000,
        },
        headers={"X-Device-Key": DEVICE_API_KEY},
    )
    assert ack_res.status_code == 200

    # 5. Verify status in DB changed to ACKNOWLEDGED
    cur.execute("SELECT status FROM commands WHERE command_id = ?", (cmd_id,))
    assert cur.fetchone()["status"] == "ACKNOWLEDGED"

    # 6. Idempotency check: repeated ACK must succeed cleanly
    repeat_ack = client.post(
        "/api/device/ack",
        json={
            "command_id": cmd_id,
            "device_id": "esp32_tower_01",
            "status": "OK",
            "duration_ms": 3000,
        },
        headers={"X-Device-Key": DEVICE_API_KEY},
    )
    assert repeat_ack.status_code == 200
    conn.close()


def test_command_expiry():
    # Insert command that expired 5 minutes ago
    conn = get_db()
    cmd_id = f"cmd_expired_{int(datetime.now(timezone.utc).timestamp())}"
    past_iso = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
    exp_iso = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    with conn:
        conn.execute(
            """
            INSERT INTO commands (command_id, device_id, action_type, payload_json, status, created_at, expires_at)
            VALUES (?, 'esp32_tower_01', 'RAISE_STRENGTH', '{}', 'PENDING', ?, ?)
            """,
            (cmd_id, past_iso, exp_iso),
        )
    conn.close()

    # Device polls commands -> should NOT receive expired command
    res = client.get("/api/device/commands", headers={"X-Device-Key": DEVICE_API_KEY})
    assert res.status_code == 200
    cmds = res.json()["commands"]
    assert not any(c["command_id"] == cmd_id for c in cmds)

    # Verify status in DB is EXPIRED
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT status FROM commands WHERE command_id = ?", (cmd_id,))
    assert cur.fetchone()["status"] == "EXPIRED"
    conn.close()


def test_dose_event_recording():
    res = client.post(
        "/api/device/dose-events",
        json={
            "device_id": "esp32_tower_01",
            "command_id": "cmd_sample",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "pump": "pump_A",
            "volume_ml": 50.0,
            "duration_ms": 3000,
            "status": "SUCCESS",
        },
        headers={"X-Device-Key": DEVICE_API_KEY},
    )
    assert res.status_code == 200
    assert res.json()["status"] == "RECORDED"
