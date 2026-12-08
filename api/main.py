"""FastAPI REST API for Hydroponics AI perception, diagnosis, and IoT control."""
from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import urllib.parse

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from api.pipeline import run_pipeline
from api.schemas import (
    AckPayload,
    CommandPayload,
    DoseEventPayload,
    ReportV1,
    TelemetryPayload,
)
from diagnosis.cases import (
    approve_action,
    get_case,
    get_db,
    init_db,
    list_cases,
    reevaluate_case,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
WEB_DIR = BASE_DIR / "web"
SAMPLES_MANIFEST = DATA_DIR / "samples_manifest.json"
MODEL_REPORT_PATH = RESULTS_DIR / "MODEL_REPORT.md"
LATEST_FRAME_PATH = DATA_DIR / "latest_frame.jpg"

DEVICE_API_KEY = os.getenv("HYDRO_DEVICE_KEY", "hydro_demo_device_key_2026")
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB max upload

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Ensure database tables exist on startup."""
    init_db()
    yield


app = FastAPI(
    title="Hydroponics AI Perception & Diagnosis API",
    version="1.0.0",
    description="Multi-modal plant health diagnosis, Bayesian nutrient intelligence, and L1 IoT dosing control.",
    lifespan=lifespan,
)

# Enable CORS for web frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------
# Security Dependency
# ---------------------------------------------------------


def verify_device_key(x_device_key: Optional[str] = Header(None)) -> str:
    """Validate device authentication header."""
    if not x_device_key or x_device_key != DEVICE_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-Device-Key authentication header.",
        )
    return x_device_key


# ---------------------------------------------------------
# Health & Status
# ---------------------------------------------------------


@app.get("/api/health")
def get_health() -> Dict[str, Any]:
    """System health check and active model verification."""
    conn = get_db()
    cur = conn.cursor()
    # Check if a telemetry packet was received within the last 15 seconds
    cur.execute("SELECT timestamp FROM telemetry ORDER BY id DESC LIMIT 1")
    row = cur.fetchone()
    conn.close()

    device_connected = False
    last_telemetry = None
    if row:
        last_telemetry = row["timestamp"]
        try:
            dt = datetime.fromisoformat(last_telemetry)
            if (datetime.now(timezone.utc) - dt).total_seconds() < 15:
                device_connected = True
        except Exception:
            pass

    return {
        "status": "ok",
        "service": "Hydroponics AI Perception & Diagnosis API",
        "version": "1.0.0",
        "active_model": "exp3_unified12 (ONNX FP32)",
        "calibrated": True,
        "temperature": 0.3642,
        "device_connected": device_connected,
        "last_telemetry_timestamp": last_telemetry,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ---------------------------------------------------------
# Web Endpoints: Perception & Diagnosis
# ---------------------------------------------------------


@app.post("/api/analyze", response_model=ReportV1)
async def analyze_plant_image(
    file: UploadFile = File(...),
    leaf_position: str = Form("all"),
    stage: str = Form("vegetative"),
    reservoir_litres: float = Form(100.0),
    override_sensors: Optional[str] = Form(None),
) -> ReportV1:
    """Upload a plant leaf photo and execute the full multi-modal diagnosis pipeline."""
    # 1. Enforce upload size limit
    contents = await file.read()
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Uploaded image exceeds maximum allowed size ({MAX_UPLOAD_BYTES / (1024*1024):.0f}MB).",
        )

    # 2. Decode image
    try:
        pil_img = Image.open(io.BytesIO(contents))
        pil_img.verify()
        pil_img = Image.open(io.BytesIO(contents))  # Reopen after verify
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid image file format: {exc}",
        )

    # 3. Parse sensor overrides if provided
    sensors_dict = None
    if override_sensors:
        try:
            sensors_dict = json.loads(override_sensors)
        except Exception:
            pass

    # Save uploaded image for case audit record
    temp_dir = DATA_DIR / "uploads"
    temp_dir.mkdir(parents=True, exist_ok=True)
    clean_fn = Path(file.filename or "upload.jpg").name
    save_name = f"upload_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{clean_fn}"
    save_path = temp_dir / save_name
    try:
        pil_img.save(save_path)
        img_rel_path = f"data/uploads/{save_name}"
    except Exception:
        img_rel_path = None

    # 4. Run pipeline
    report = run_pipeline(
        img=pil_img,
        leaf_position=leaf_position,
        stage=stage,
        reservoir_litres=reservoir_litres,
        sensors_override=sensors_dict,
        image_path=img_rel_path,
    )
    return report


@app.get("/api/samples")
def list_samples() -> List[Dict[str, Any]]:
    """List verified evaluation test-split sample images from manifest."""
    if not SAMPLES_MANIFEST.exists():
        return []
    with open(SAMPLES_MANIFEST, "r") as f:
        samples = json.load(f)
    return samples


@app.get("/api/samples/{sample_id}/image")
def get_sample_image(sample_id: str):
    """Serve sample image file for preview."""
    if not SAMPLES_MANIFEST.exists():
        raise HTTPException(status_code=404, detail="Samples manifest not found.")
    with open(SAMPLES_MANIFEST, "r") as f:
        samples = json.load(f)

    target = next((s for s in samples if s["id"] == sample_id), None)
    if not target:
        raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found.")

    img_path = BASE_DIR / target["path"]
    if not img_path.exists():
        raise HTTPException(status_code=404, detail=f"Image file '{target['path']}' missing on disk.")

    return FileResponse(img_path)


@app.post("/api/analyze-sample/{sample_id}", response_model=ReportV1)
def analyze_sample(
    sample_id: str,
    leaf_position: Optional[str] = Query(None),
    stage: Optional[str] = Query(None),
    reservoir_litres: float = Query(100.0),
    override_sensors: Optional[str] = Query(None),
) -> ReportV1:
    """Run full diagnosis pipeline directly on a verified test sample image."""
    if not SAMPLES_MANIFEST.exists():
        raise HTTPException(status_code=404, detail="Samples manifest not found.")
    with open(SAMPLES_MANIFEST, "r") as f:
        samples = json.load(f)

    target = next((s for s in samples if s["id"] == sample_id), None)
    if not target:
        raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found.")

    img_path = BASE_DIR / target["path"]
    if not img_path.exists():
        raise HTTPException(status_code=404, detail=f"Image file '{target['path']}' missing on disk.")

    pil_img = Image.open(img_path)
    pos = leaf_position or target.get("default_position", "all")
    st = stage or target.get("default_stage", "vegetative")

    sensors_dict = None
    if override_sensors:
        try:
            sensors_dict = json.loads(override_sensors)
        except Exception:
            pass

    report = run_pipeline(
        img=pil_img,
        leaf_position=pos,
        stage=st,
        reservoir_litres=reservoir_litres,
        sensors_override=sensors_dict,
        image_path=target["path"],
    )
    return report


# ---------------------------------------------------------
# Case Management & Longitudinal Follow-Up
# ---------------------------------------------------------


@app.get("/api/cases")
def get_cases(
    status_filter: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
) -> List[Dict[str, Any]]:
    """List historical diagnosis cases with optional status filter."""
    return list_cases(status_filter=status_filter, limit=limit)


@app.get("/api/cases/{case_id}")
def get_case_detail(case_id: str) -> Dict[str, Any]:
    """Retrieve complete case history: observations, actions, outcomes, and timeline."""
    c = get_case(case_id)
    if not c:
        raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
    return c


@app.post("/api/cases/{case_id}/approve-action/{action_id}")
def approve_case_action(case_id: str, action_id: int) -> Dict[str, Any]:
    """Human Evaluator approval of an action (L1 Autonomy Invariant). Dispatches command to device queue."""
    c = get_case(case_id)
    if not c:
        raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")

    try:
        res = approve_action(action_id=action_id)
        return {
            "status": "APPROVED",
            "message": "Action approved by human operator. Command queued for device execution.",
            "details": res,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/cases/{case_id}/recheck", response_model=ReportV1)
async def recheck_case_observation(
    case_id: str,
    file: UploadFile = File(...),
    stage: Optional[str] = Form(None),
    override_sensors: Optional[str] = Form(None),
) -> ReportV1:
    """Submit a follow-up photo to recheck plant progress after 48h/5d treatment window."""
    c = get_case(case_id)
    if not c:
        raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")

    contents = await file.read()
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Uploaded file exceeds 15MB limit.",
        )

    try:
        pil_img = Image.open(io.BytesIO(contents))
        pil_img.verify()
        pil_img = Image.open(io.BytesIO(contents))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image format: {exc}")

    temp_dir = DATA_DIR / "uploads"
    temp_dir.mkdir(parents=True, exist_ok=True)
    clean_fn = Path(file.filename or "recheck.jpg").name
    save_name = f"recheck_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{clean_fn}"
    save_path = temp_dir / save_name
    pil_img.save(save_path)

    sensors_dict = None
    if override_sensors:
        try:
            sensors_dict = json.loads(override_sensors)
        except Exception:
            pass

    st = stage or c["stage"]
    report = run_pipeline(
        img=pil_img,
        leaf_position=c["leaf_position"],
        stage=st,
        reservoir_litres=c["reservoir_litres"],
        sensors_override=sensors_dict,
        case_id=case_id,
        image_path=f"data/uploads/{save_name}",
    )
    return report


# ---------------------------------------------------------
# Device Communication Endpoints (IoT Protocol)
# ---------------------------------------------------------


@app.post("/api/device/telemetry")
def receive_device_telemetry(
    payload: TelemetryPayload,
    auth: str = Depends(verify_device_key),
) -> Dict[str, Any]:
    """Ingest real-time sensor telemetry from ESP32/Pi hardware controller."""
    now_iso = datetime.now(timezone.utc).isoformat()
    ppfd = round(payload.lux * 0.0185, 1) if payload.lux is not None else None
    dli = round(ppfd * 3600.0 * 16.0 / 1e6, 2) if ppfd is not None else None

    conn = get_db()
    with conn:
        conn.execute(
            """
            INSERT INTO telemetry (
                timestamp, device_id, ph, tds, water_c, air_c, rh, lux, ppfd, dli, raw_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                payload.timestamp or now_iso,
                payload.device_id,
                payload.ph,
                payload.tds,
                payload.water_c,
                payload.air_c,
                payload.rh,
                payload.lux,
                ppfd,
                dli,
                json.dumps(payload.model_dump()),
            ),
        )
    conn.close()
    return {"status": "OK", "recorded_at": now_iso}


@app.get("/api/sensors/latest")
def get_latest_sensors() -> Dict[str, Any]:
    """Public read endpoint: returns latest real-time sensor readings for frontend dashboard."""
    from api.pipeline import get_latest_sensors_from_db

    sensors = get_latest_sensors_from_db()
    ppfd = round(sensors.get("lux", 25000.0) * 0.0185, 1)
    dli = round(ppfd * 3600.0 * 16.0 / 1e6, 2)
    return {
        "sensors": sensors,
        "derived": {"ppfd": ppfd, "dli": dli},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/device/commands")
def poll_device_commands(
    auth: str = Depends(verify_device_key),
) -> Dict[str, Any]:
    """Device command queue poll: returns pending commands and marks them dispatched."""
    now_iso = datetime.now(timezone.utc).isoformat()
    conn = get_db()
    cur = conn.cursor()

    # Expire old stale commands
    conn.execute("UPDATE commands SET status = 'EXPIRED' WHERE status = 'PENDING' AND expires_at < ?", (now_iso,))

    cur.execute("SELECT * FROM commands WHERE status = 'PENDING' ORDER BY id ASC")
    rows = cur.fetchall()

    pending_list = []
    with conn:
        for r in rows:
            pending_list.append(
                {
                    "command_id": r["command_id"],
                    "action": r["action_type"],
                    "payload": json.loads(r["payload_json"]),
                    "created_at": r["created_at"],
                    "expires_at": r["expires_at"],
                }
            )
            # Mark dispatched
            conn.execute(
                "UPDATE commands SET status = 'DISPATCHED', dispatched_at = ? WHERE id = ?",
                (now_iso, r["id"]),
            )
    conn.close()
    return {"commands": pending_list}


@app.post("/api/device/ack")
def acknowledge_command(
    ack: AckPayload,
    auth: str = Depends(verify_device_key),
) -> Dict[str, Any]:
    """Device acknowledges execution completion. Idempotent for repeated ACKs."""
    now_iso = datetime.now(timezone.utc).isoformat()
    conn = get_db()
    with conn:
        conn.execute(
            "UPDATE commands SET status = 'ACKNOWLEDGED', acked_at = ? WHERE command_id = ?",
            (now_iso, ack.command_id),
        )
    conn.close()
    return {"status": "OK", "command_id": ack.command_id, "acknowledged_at": now_iso}


@app.post("/api/device/dose-events")
def record_dose_event(
    event: DoseEventPayload,
    auth: str = Depends(verify_device_key),
) -> Dict[str, Any]:
    """Record physical dosing telemetry from device pumps."""
    conn = get_db()
    with conn:
        conn.execute(
            """
            INSERT INTO dose_events (device_id, command_id, timestamp, pump, volume_ml, duration_ms, status)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.device_id,
                event.command_id,
                event.timestamp,
                event.pump,
                event.volume_ml,
                event.duration_ms,
                event.status,
            ),
        )
    conn.close()
    return {"status": "RECORDED"}


@app.post("/api/device/frame")
async def upload_camera_frame(
    request: Request,
    auth: str = Depends(verify_device_key),
) -> Dict[str, Any]:
    """Accept incoming camera frame from device."""
    body = await request.body()
    if len(body) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Frame exceeds maximum size.")

    LATEST_FRAME_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LATEST_FRAME_PATH, "wb") as f:
        f.write(body)

    return {"status": "FRAME_RECEIVED", "bytes": len(body)}


@app.get("/api/stream")
async def get_camera_frame():
    """Serve the latest captured camera frame."""
    # 1. Try pulling instantaneous fresh frame from Pi stream server
    try:
        import httpx
        async with httpx.AsyncClient(timeout=1.5) as client:
            r = await client.get("http://192.168.137.111:8080/frame.jpg")
            if r.status_code == 200 and len(r.content) > 1000:
                with open(LATEST_FRAME_PATH, "wb") as f:
                    f.write(r.content)
                return Response(content=r.content, media_type="image/jpeg")
    except Exception:
        pass

    if not LATEST_FRAME_PATH.exists():
        samples = list((DATA_DIR / "unified12" / "test").glob("*/*.jpg"))
        if samples:
            return FileResponse(samples[0])
        raise HTTPException(status_code=404, detail="No camera frame captured yet.")
    return FileResponse(LATEST_FRAME_PATH, media_type="image/jpeg")


@app.get("/api/live-stream")
async def get_live_mjpeg_stream():
    """Serve ultra-smooth 20 FPS MJPEG stream from Raspberry Pi camera."""
    import asyncio

    async def stream_proxy():
        while True:
            reader, writer = None, None
            try:
                reader, writer = await asyncio.wait_for(
                    asyncio.open_connection("192.168.137.111", 8080),
                    timeout=2.0
                )
                writer.write(b"GET /stream HTTP/1.1\r\nHost: 192.168.137.111\r\nConnection: close\r\n\r\n")
                await writer.drain()

                # Consume HTTP response headers until empty line
                while True:
                    line = await reader.readline()
                    if line in (b"\r\n", b"\n", b""):
                        break

                # Stream continuous MJPEG stream directly
                while not reader.at_eof():
                    chunk = await reader.read(8192)
                    if not chunk:
                        break
                    yield chunk

            except Exception:
                # Fallback to local cached frame if Pi stream drops temporarily
                if LATEST_FRAME_PATH.exists():
                    try:
                        with open(LATEST_FRAME_PATH, "rb") as f:
                            fb = f.read()
                        yield (
                            b"--FRAME\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            b"Content-Length: " + str(len(fb)).encode() + b"\r\n\r\n"
                            + fb
                            + b"\r\n"
                        )
                    except Exception:
                        pass
                await asyncio.sleep(1.0)
            finally:
                if writer:
                    try:
                        writer.close()
                        await writer.wait_closed()
                    except Exception:
                        pass

    return StreamingResponse(
        stream_proxy(),
        media_type="multipart/x-mixed-replace; boundary=FRAME",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
            "Access-Control-Allow-Origin": "*",
        }
    )


# ---------------------------------------------------------
# Model Evaluation Report & Artifacts
# ---------------------------------------------------------


@app.get("/api/model-report")
def get_model_report() -> Dict[str, Any]:
    """Return Model Report markdown and evaluation artifact paths."""
    markdown_content = ""
    if MODEL_REPORT_PATH.exists():
        markdown_content = MODEL_REPORT_PATH.read_text(encoding="utf-8")

    artifacts = {
        "exp3_confusion_matrix": "/api/artifacts/exp3_unified12/confusion_matrix.png",
        "exp3_calibration": "/api/artifacts/exp3_unified12/calibration_reliability.png",
        "exp3_robustness": "/api/artifacts/exp3_unified12/robustness_chart.png",
        "exp3_gradcam_grid": "/api/artifacts/exp3_unified12/gradcam/gradcam_grid.png",
        "exp2_domain_shift_cm": "/api/artifacts/exp2_domain_shift/confusion_matrix.png",
        "exp1_confusion_matrix": "/api/artifacts/exp1_mendeley7/confusion_matrix.png",
        "exp1_calibration": "/api/artifacts/exp1_mendeley7/calibration_reliability.png",
    }

    # Summary metrics
    metrics = {
        "exp3_test_acc": 97.61,
        "exp3_macro_f1": 96.37,
        "exp2_domain_shift_drop": 72.22,
        "exp3_ece_before": 0.2292,
        "exp3_ece_after": 0.0072,
        "exp3_optimal_temperature": 0.3642,
    }

    return {
        "markdown": markdown_content,
        "artifacts": artifacts,
        "metrics": metrics,
    }


@app.get("/api/artifacts/{artifact_path:path}")
def get_artifact(artifact_path: str):
    """Serve evaluation images from results directory."""
    clean_path = urllib.parse.unquote(artifact_path).lstrip("/")
    target = RESULTS_DIR / clean_path
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail=f"Artifact '{artifact_path}' not found.")
    return FileResponse(target)


# ---------------------------------------------------------
# Static Web Dashboard Mount
# ---------------------------------------------------------

if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
