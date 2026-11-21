# Hydroponics AI REST API Reference (v1.0.0)

The Hydroponics AI API coordinates computer vision perception, Bayesian nutrient intelligence, and L1 IoT hardware actuator control.

All endpoints adhere to the OpenAPI 3.1 specification, accessible interactively at `http://localhost:8000/docs`.

---

## 1. Authentication & Security

- **Web Endpoints:** Open to localhost for evaluator dashboard and browser integration.
- **Hardware Controller Endpoints (`/api/device/*`):** Require the `X-Device-Key` HTTP header.
  - Default development key: `hydro_demo_device_key_2026` (overridable via `HYDRO_DEVICE_KEY` environment variable).
  - Missing or invalid key yields `401 Unauthorized`.
- **Upload Size Limit:** Maximum 15 MB per image file. Larger uploads return `413 Request Entity Too Large`.

---

## 2. Web & Evaluation Endpoints

### `GET /api/health`
System status, active model verification, calibration parameters, and IoT device connection state.

**Example Request:**
```bash
curl -X GET http://localhost:8000/api/health
```

**Example Response:**
```json
{
  "status": "ok",
  "service": "Hydroponics AI Perception & Diagnosis API",
  "version": "1.0.0",
  "active_model": "exp3_unified12 (ONNX FP32)",
  "calibrated": true,
  "temperature": 0.3642,
  "device_connected": true,
  "last_telemetry_timestamp": "2026-11-21T17:20:00Z",
  "timestamp": "2026-11-21T17:20:02Z"
}
```

---

### `POST /api/analyze`
Upload a leaf photo and run the complete multi-modal diagnosis pipeline.

**Parameters (multipart/form-data):**
- `file` (binary, required): Image file (JPEG, PNG, WebP).
- `leaf_position` (string, optional): `"old"`, `"new"`, `"all"`, `"unknown"` (default: `"all"`).
- `stage` (string, optional): `"seedling"`, `"vegetative"`, `"flowering_fruiting"` (default: `"vegetative"`).
- `reservoir_litres` (float, optional): System reservoir volume in litres (default: `100.0`).
- `override_sensors` (JSON string, optional): Manual sensor overrides e.g. `'{"tds": 500, "ph": 6.1}'`.

**Example Request:**
```bash
curl -X POST http://localhost:8000/api/analyze \
  -F "file=@data/unified12/test/Magnesium_Deficiency/sample.jpg" \
  -F "leaf_position=old" \
  -F "stage=vegetative" \
  -F "reservoir_litres=100.0"
```

**Example Response (Report JSON v1 schema):**
```json
{
  "version": "v1",
  "image_quality": {
    "passed": true,
    "blur_score": 182.4,
    "brightness": 142.1,
    "contrast": 32.8,
    "leaf_present_ratio": 0.521,
    "warnings": []
  },
  "disease": {
    "name": null,
    "confidence": 0.012,
    "is_disease": false,
    "top3": [
      {"class": "Magnesium_Deficiency", "prob": 0.9841},
      {"class": "Leaf_Miner", "prob": 0.0158},
      {"class": "healthy", "prob": 0.0001}
    ],
    "cure_steps": [],
    "source_url": null,
    "disclaimer": "DRAFT: Educational only."
  },
  "nutrient": {
    "probability_pct": {
      "Mg": 50.6,
      "N": 18.2,
      "K": 12.1,
      "healthy": 8.4,
      "Fe": 4.2
    },
    "top": "Mg",
    "runner_up": "N",
    "confidence": "high",
    "reasons": ["image:Mg model", "symptom:interveinal", "position:old"],
    "severity": {"tier": "moderate", "affected_fraction": 0.28, "index_0_100": 35},
    "strength_gap_pct": 33.3,
    "estimate_label": "ESTIMATE from an assumption-based rule model, not a direct measurement"
  },
  "environment": {
    "sensors": {
      "ph": {"value": 6.1, "status": "ok", "target_range": "5.5 - 6.5", "unit": "pH"},
      "tds": {"value": 500.0, "status": "low", "target_range": "650 - 850 (Target 750)", "unit": "ppm"}
    },
    "ppfd": 518.0,
    "dli": 29.8,
    "rules_fired": ["tds_below_target"]
  },
  "action": {
    "actions": [
      {
        "type": "RAISE_STRENGTH",
        "delta_ppm": 100.0,
        "from_ppm": 500.0,
        "to_ppm": 600.0,
        "ml_each_stock_A_and_B": 99.0,
        "reservoir_litres": 100.0,
        "reason": "measured solution strength is below the stage target (a measured fact, not a diagnosis)",
        "status": "PENDING_APPROVAL",
        "action_id": 14
      }
    ],
    "hold_nutrient_change": false,
    "recheck_hours": 48,
    "plant_recheck_hours": 120,
    "requires_approval": true
  },
  "case": {
    "id": "case_20261121_172000_183a9f",
    "status": "OPEN",
    "check_windows": {
      "chemistry_hours_min": 48,
      "chemistry_hours_max": 72,
      "visual_days_min": 5,
      "visual_days_max": 7
    }
  },
  "provenance": {
    "model_id": "exp3_unified12",
    "version": "1.0.0",
    "onnx_path": "results/exp3_unified12/vision.onnx",
    "temperature": 0.3642,
    "calibrated": true,
    "timestamp": "2026-11-21T17:20:00.123456Z"
  },
  "limits": {
    "assumptions": [
      "Vision model estimates surface symptom patterns; it does NOT measure tissue or solution ion content.",
      "Bayesian likelihood scores represent evidence compatibility, not laboratory tissue analysis."
    ],
    "cannot_replace_lab": "This software does not replace an accredited ICP-OES leaf tissue test or pathogen culture plate.",
    "warnings": []
  }
}
```

---

### `GET /api/samples`
Returns the 12 verified test-split samples from `data/samples_manifest.json`.

**Example Request:**
```bash
curl -X GET http://localhost:8000/api/samples
```

---

### `POST /api/analyze-sample/{sample_id}`
Executes diagnosis directly on a selected test sample image without re-uploading file bytes.

**Example Request:**
```bash
curl -X POST "http://localhost:8000/api/analyze-sample/sample_06_magnesium_deficiency?stage=vegetative&leaf_position=old"
```

---

### `POST /api/cases/{case_id}/approve-action/{action_id}`
Human Evaluator approval of a proposed dosing action (**L1 Autonomy Invariant**).
Transitions action to `APPROVED` and inserts a command in the hardware queue.

**Example Request:**
```bash
curl -X POST http://localhost:8000/api/cases/case_20261121_172000_183a9f/approve-action/14
```

**Example Response:**
```json
{
  "status": "APPROVED",
  "message": "Action approved by human operator. Command queued for device execution.",
  "details": {
    "command_id": "cmd_20261121_172010_14",
    "status": "APPROVED",
    "payload": {
      "command_id": "cmd_20261121_172010_14",
      "action": "RAISE_STRENGTH",
      "pump_A_ml": 99.0,
      "pump_B_ml": 99.0,
      "duration_ms": 66033,
      "reason": "measured solution strength is below the stage target (a measured fact, not a diagnosis)"
    }
  }
}
```

---

### `POST /api/cases/{case_id}/recheck`
Upload a follow-up image to track plant recovery against previous baseline.

**Example Request:**
```bash
curl -X POST http://localhost:8000/api/cases/case_20261121_172000_183a9f/recheck \
  -F "file=@data/unified12/test/healthy/sample.jpg"
```

---

### `GET /api/model-report`
Returns Markdown report text, summary metrics (accuracy, F1, calibration ECE), and visual artifact URLs.

---

## 3. IoT Hardware Controller Protocol

All endpoints below require header: `X-Device-Key: hydro_demo_device_key_2026`.

### `POST /api/device/telemetry`
Publish real-time sensor measurements from ESP32/Pi.

**Payload Schema (`protocol/telemetry.schema.json`):**
```json
{
  "device_id": "esp32_tower_01",
  "timestamp": "2026-11-21T17:21:00Z",
  "ph": 6.02,
  "tds": 752.0,
  "water_c": 21.4,
  "air_c": 23.5,
  "rh": 61.2,
  "lux": 28500.0,
  "battery_v": 12.38
}
```

---

### `GET /api/device/commands`
Device polls for pending dosing or actuator commands. Returns pending list and marks them `DISPATCHED`.

**Response Schema (`protocol/command.schema.json`):**
```json
{
  "commands": [
    {
      "command_id": "cmd_20261121_172010_14",
      "action": "RAISE_STRENGTH",
      "payload": {
        "pump_A_ml": 99.0,
        "pump_B_ml": 99.0,
        "duration_ms": 3000
      },
      "created_at": "2026-11-21T17:20:10Z",
      "expires_at": "2026-11-21T17:30:10Z"
    }
  ]
}
```

---

### `POST /api/device/ack`
Device confirms completion of command execution. Idempotent.

**Payload Schema (`protocol/ack.schema.json`):**
```json
{
  "command_id": "cmd_20261121_172010_14",
  "device_id": "esp32_tower_01",
  "status": "OK",
  "duration_ms": 3000,
  "error_message": null
}
```

---

### `POST /api/device/dose-events`
Device logs physical pump dispense events for audit trail.

**Payload Schema (`protocol/dose_event.schema.json`):**
```json
{
  "device_id": "esp32_tower_01",
  "command_id": "cmd_20261121_172010_14",
  "timestamp": "2026-11-21T17:21:05Z",
  "pump": "pump_A",
  "volume_ml": 99.0,
  "duration_ms": 1500,
  "status": "SUCCESS"
}
```

---

### `POST /api/device/frame` & `GET /api/stream`
Hardware camera frame upload and stream preview.
- `POST /api/device/frame`: Body contains raw JPEG image bytes.
- `GET /api/stream`: Serves latest JPEG frame.
