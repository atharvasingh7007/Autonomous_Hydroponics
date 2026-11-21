"""Perception and diagnosis pipeline for Hydroponics AI.

Coordinates:
  1. Image quality gate (blur, brightness, contrast, leaf presence)
  2. Calibrated Vision Model inference (Unified-12 ONNX with temperature scaling)
  3. Vision adapter mapping (disease vs nutrient vs healthy)
  4. Visual colour-symptom extraction (chlorosis, interveinal, scorch, purple)
  5. Multi-modal Bayesian nutrient diagnosis (integrates image, symptoms, sensors, stage, leaf position)
  6. Action planning (L1 advisory dosing with step caps and pH/disease holds)
  7. Disease care protocol integration (from config/disease_care.toml)
  8. Case management persistence (SQLite)
  9. Assembles versioned Report JSON v1
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import tomllib
import warnings

import numpy as np
import onnxruntime as ort
from PIL import Image

from api.schemas import (
    ActionItem,
    ActionReport,
    CandidateScore,
    CaseReport,
    CaseWindows,
    DiseaseReport,
    EnvironmentReport,
    ImageQualitySchema,
    LimitsReport,
    NutrientReport,
    NutrientSeverity,
    ProvenanceReport,
    ReportV1,
    SensorStatus,
)
from diagnosis.cases import (
    approve_action,
    create_case,
    get_case,
    record_action,
    record_observation,
    reevaluate_case,
)
from diagnosis.model_adapter import UNIFIED_12_CLASSES, adapt_vision_prediction
from diagnosis.nutrient_engine import diagnose, load_kb, normalize_stage, plan_action
from vision.symptoms import check_image_quality, extract_symptoms

# Model paths
BASE_DIR = Path(__file__).resolve().parent.parent
ONNX_PATH = BASE_DIR / "results" / "exp3_unified12" / "vision.onnx"
CALIBRATION_PATH = BASE_DIR / "config" / "calibration.toml"
DISEASE_CARE_PATH = BASE_DIR / "config" / "disease_care.toml"

# Global session cache
_ONNX_SESSION: Optional[ort.InferenceSession] = None
_OPTIMAL_TEMPERATURE: float = 0.3642
_DISEASE_CARE_CACHE: Optional[Dict[str, Any]] = None


def get_onnx_session() -> Optional[ort.InferenceSession]:
    """Retrieve or initialize singleton ONNX inference session."""
    global _ONNX_SESSION
    if _ONNX_SESSION is None and ONNX_PATH.exists():
        try:
            _ONNX_SESSION = ort.InferenceSession(
                str(ONNX_PATH), providers=["CPUExecutionProvider"]
            )
        except Exception as exc:
            warnings.warn(f"Failed to load ONNX model from {ONNX_PATH}: {exc}")
            _ONNX_SESSION = None
    return _ONNX_SESSION


def load_calibration_temperature() -> float:
    """Load optimal temperature parameter from config/calibration.toml."""
    global _OPTIMAL_TEMPERATURE
    if CALIBRATION_PATH.exists():
        try:
            with open(CALIBRATION_PATH, "rb") as f:
                data = tomllib.load(f)
            t = data.get("exp3_unified12", {}).get("temperature")
            if t and float(t) > 0.0:
                _OPTIMAL_TEMPERATURE = float(t)
        except Exception:
            pass
    return _OPTIMAL_TEMPERATURE


def load_disease_care() -> Dict[str, Any]:
    """Load hydroponic disease care protocols from config/disease_care.toml."""
    global _DISEASE_CARE_CACHE
    if _DISEASE_CARE_CACHE is None:
        if DISEASE_CARE_PATH.exists():
            with open(DISEASE_CARE_PATH, "rb") as f:
                _DISEASE_CARE_CACHE = tomllib.load(f)
        else:
            _DISEASE_CARE_CACHE = {"meta": {}, "care": {}}
    return _DISEASE_CARE_CACHE


def preprocess_image_for_onnx(img: Image.Image) -> np.ndarray:
    """Preprocess PIL image into standard ImageNet normalized tensor [1, 3, 224, 224]."""
    resized = img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0  # [224, 224, 3]

    # ImageNet mean and std
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    normalized = (arr - mean) / std

    # Transpose to [1, 3, 224, 224]
    tensor = np.transpose(normalized, (2, 0, 1))
    return np.expand_dims(tensor, axis=0)


def predict_vision(
    img: Image.Image,
    model_override: Optional[str] = None,
) -> Tuple[Dict[str, float], bool]:
    """Execute vision model inference with temperature-scaled probabilities.

    Returns:
        Tuple of (probability_dict across UNIFIED_12_CLASSES, is_real_onnx_model: bool)
    """
    session = get_onnx_session()
    temperature = load_calibration_temperature()

    if session is not None and model_override != "mock":
        # Real ONNX model inference
        tensor = preprocess_image_for_onnx(img)
        input_name = session.get_inputs()[0].name
        raw_logits = session.run(None, {input_name: tensor})[0][0]

        # Apply temperature scaling to logits
        scaled_logits = raw_logits / max(0.01, temperature)
        shifted = scaled_logits - np.max(scaled_logits)
        exp_logits = np.exp(shifted)
        probs = exp_logits / np.sum(exp_logits)

        prob_dict = {
            cls: float(probs[i]) for i, cls in enumerate(UNIFIED_12_CLASSES)
        }
        return prob_dict, True

    # Fallback deterministic mock mode (only used if ONNX file is completely missing)
    # Generate deterministic pseudo-probabilities based on image content hash
    img_bytes = img.tobytes()
    digest = int(hashlib.md5(img_bytes).hexdigest()[:8], 16)
    idx = digest % len(UNIFIED_12_CLASSES)

    prob_dict = {cls: 0.02 for cls in UNIFIED_12_CLASSES}
    prob_dict[UNIFIED_12_CLASSES[idx]] = 0.78
    return prob_dict, False


def get_latest_sensors_from_db() -> Dict[str, float]:
    """Retrieve the latest telemetry readings from SQLite database."""
    from diagnosis.cases import get_db

    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT ph, tds, water_c, air_c, rh, lux FROM telemetry ORDER BY id DESC LIMIT 1")
    row = cur.fetchone()
    conn.close()

    if row and row["ph"] is not None:
        return {
            "ph": float(row["ph"]),
            "tds": float(row["tds"]),
            "water_c": float(row["water_c"]),
            "air_c": float(row["air_c"]),
            "rh": float(row["rh"]),
            "lux": float(row["lux"]) if row["lux"] is not None else 25000.0,
        }

    # Default target baseline sensors
    return {
        "ph": 6.0,
        "tds": 750.0,
        "water_c": 21.0,
        "air_c": 23.5,
        "rh": 62.0,
        "lux": 25000.0,
    }


def evaluate_environmental_sensors(
    sensors: Dict[str, float], stage: str, kb: Dict[str, Any]
) -> EnvironmentReport:
    """Calculate sensor statuses, PPFD, and DLI against crop stage targets."""
    st = normalize_stage(stage)
    band = kb["stage_bands"][st]
    plan = kb["plan"]

    status_dict: Dict[str, SensorStatus] = {}

    # 1. pH (5.5 - 6.5)
    ph_val = float(sensors.get("ph", 6.0))
    ph_low = float(plan.get("ph_low", 5.5))
    ph_high = float(plan.get("ph_high", 6.5))
    ph_stat = "ok" if ph_low <= ph_val <= ph_high else ("low" if ph_val < ph_low else "high")
    status_dict["ph"] = SensorStatus(
        value=round(ph_val, 2),
        status=ph_stat,
        target_range=f"{ph_low:.1f} - {ph_high:.1f}",
        unit="pH",
    )

    # 2. TDS (stage band)
    tds_val = float(sensors.get("tds", 750.0))
    tds_low = float(band["low"])
    tds_high = float(band["high"])
    tds_stat = "ok" if tds_low <= tds_val <= tds_high else ("low" if tds_val < tds_low else "high")
    status_dict["tds"] = SensorStatus(
        value=round(tds_val, 1),
        status=tds_stat,
        target_range=f"{tds_low:.0f} - {tds_high:.0f} (Target {band['target']:.0f})",
        unit="ppm",
    )

    # 3. Water Temp (18 - 24 °C)
    w_val = float(sensors.get("water_c", 21.0))
    w_stat = "ok" if 18.0 <= w_val <= 24.0 else ("low" if w_val < 18.0 else "high")
    status_dict["water_c"] = SensorStatus(
        value=round(w_val, 1),
        status=w_stat,
        target_range="18.0 - 24.0",
        unit="°C",
    )

    # 4. Air Temp (19 - 26 °C)
    air_val = float(sensors.get("air_c", 23.0))
    air_stat = "ok" if 19.0 <= air_val <= 26.0 else ("low" if air_val < 19.0 else "high")
    status_dict["air_c"] = SensorStatus(
        value=round(air_val, 1),
        status=air_stat,
        target_range="19.0 - 26.0",
        unit="°C",
    )

    # 5. Relative Humidity (50 - 70 %)
    rh_val = float(sensors.get("rh", 60.0))
    rh_stat = "ok" if 50.0 <= rh_val <= 70.0 else ("low" if rh_val < 50.0 else "high")
    status_dict["rh"] = SensorStatus(
        value=round(rh_val, 1),
        status=rh_stat,
        target_range="50.0 - 70.0",
        unit="%",
    )

    # 6. Lux -> PPFD -> DLI
    ppfd: Optional[float] = None
    dli: Optional[float] = None
    if "lux" in sensors and sensors["lux"] is not None:
        lux_val = float(sensors["lux"])
        # Sunlight/White LED conversion factor ~ 0.0185 umol/m^2/s per lux
        ppfd = round(lux_val * 0.0185, 1)
        # Daily Light Integral for 16-hour greenhouse photoperiod:
        # DLI (mol/m^2/day) = PPFD * 3600 * 16 / 1e6
        dli = round(ppfd * 3600.0 * 16.0 / 1e6, 2)

        lux_stat = "ok" if 15000.0 <= lux_val <= 45000.0 else ("low" if lux_val < 15000.0 else "high")
        status_dict["lux"] = SensorStatus(
            value=round(lux_val, 0),
            status=lux_stat,
            target_range="20000 - 40000",
            unit="lux",
        )

    return EnvironmentReport(sensors=status_dict, ppfd=ppfd, dli=dli, rules_fired=[])


def run_pipeline(
    img: Image.Image,
    leaf_position: str = "all",
    stage: str = "vegetative",
    reservoir_litres: float = 100.0,
    sensors_override: Optional[Dict[str, float]] = None,
    case_id: Optional[str] = None,
    image_path: Optional[str] = None,
) -> ReportV1:
    """Execute end-to-end perception, diagnosis, and action-planning pipeline."""
    now_iso = datetime.now(timezone.utc).isoformat()
    kb = load_kb()
    stage_norm = normalize_stage(stage)

    # 1. Quality Gate
    quality_result = check_image_quality(img)
    quality_schema = ImageQualitySchema(
        passed=quality_result["passed"],
        blur_score=quality_result["blur_score"],
        brightness=quality_result["brightness"],
        contrast=quality_result["contrast"],
        leaf_present_ratio=quality_result["leaf_present_ratio"],
        warnings=quality_result["warnings"],
    )

    # 2. Vision Inference with Temperature Scaling
    prob_dict, is_onnx = predict_vision(img)
    temp = load_calibration_temperature()

    # 3. Model Adapter
    adapted_evidence = adapt_vision_prediction(prob_dict)

    # 4. Extract Symptom Features
    symptoms = extract_symptoms(img)

    # 5. Sensors
    sensors = get_latest_sensors_from_db()
    if sensors_override:
        sensors.update({k: float(v) for k, v in sensors_override.items() if v is not None})

    # 6. Nutrient Engine Diagnosis
    diag_input = {
        "image": {
            "p_mg": adapted_evidence["p_mg"],
            "p_healthy": adapted_evidence["p_healthy"],
            "p_disease": adapted_evidence["p_disease"],
            "disease_name": adapted_evidence["disease_name"],
        },
        "symptoms": symptoms,
        "position": leaf_position,
        "stage": stage_norm,
        "sensors": sensors,
    }
    diagnosis_output = diagnose(diag_input, kb=kb)

    # 7. Action Planning
    plan_output = plan_action(
        diagnosis_output, sensors, stage=stage_norm, litres=reservoir_litres, kb=kb
    )

    # 8. Environmental Report
    env_report = evaluate_environmental_sensors(sensors, stage=stage_norm, kb=kb)
    env_report.rules_fired = diagnosis_output.get("sensor_rules_fired", [])

    # 9. Disease Protocol Integration
    disease_care_all = load_disease_care()
    care_dict = disease_care_all.get("care", {})
    is_disease = bool(diagnosis_output.get("disease_first", False))
    primary_disease = adapted_evidence.get("disease_name") if is_disease else None
    disease_info = care_dict.get(primary_disease or "", {}) if is_disease else {}

    cure_steps: List[str] = disease_info.get("hydroponic_cure_steps", []) if is_disease else []
    source_url: Optional[str] = disease_info.get("source_url") if is_disease else None
    disclaimer: str = disease_care_all.get("meta", {}).get(
        "disclaimer",
        "DRAFT: Educational suggestions from university extension services. Consult IPM specialist.",
    )

    disease_report = DiseaseReport(
        name=primary_disease,
        confidence=round(float(adapted_evidence.get("p_disease", 0.0)), 4),
        is_disease=is_disease,
        top3=[
            CandidateScore(classification=item["class"], prob=round(item["prob"], 4))
            for item in adapted_evidence["top3"]
        ],
        cure_steps=cure_steps,
        source_url=source_url,
        disclaimer=disclaimer,
    )

    # 10. Nutrient Report
    nutrient_report = NutrientReport(
        probability_pct=diagnosis_output["probability_pct"],
        top=diagnosis_output["top"],
        runner_up=diagnosis_output["runner_up"],
        confidence=diagnosis_output["confidence"],
        reasons=diagnosis_output["reasons_for_top"],
        severity=NutrientSeverity(
            tier=diagnosis_output["severity"]["tier"],
            affected_fraction=round(diagnosis_output["severity"]["affected_fraction"], 3),
            index_0_100=diagnosis_output["severity"]["index_0_100"],
        ),
        strength_gap_pct=diagnosis_output.get("strength_gap_pct"),
        estimate_label=diagnosis_output.get(
            "label", "ESTIMATE from an assumption-based rule model, not a direct measurement"
        ),
    )

    # 11. Case Management (Create or Re-evaluate)
    if case_id is None:
        case_id = create_case(
            stage=stage_norm,
            leaf_position=leaf_position,
            reservoir_litres=reservoir_litres,
            initial_diagnosis_top=diagnosis_output["top"],
            notes="Case initiated via Analyze Plant API.",
        )
        record_observation(
            case_id=case_id,
            symptoms=symptoms,
            diagnosis=diagnosis_output,
            sensors=sensors,
            image_quality=quality_result,
            image_path=image_path,
        )
        current_case_status = "OPEN"
    else:
        # Re-evaluation of existing case
        eval_res = reevaluate_case(
            case_id=case_id,
            symptoms=symptoms,
            diagnosis=diagnosis_output,
            sensors=sensors,
            image_quality=quality_result,
            image_path=image_path,
        )
        current_case_status = eval_res["status"]

    # 12. Actions Persistence & Packaging
    action_items: List[ActionItem] = []
    for act in plan_output.get("actions", []):
        act_id = record_action(
            case_id=case_id,
            action_type=act["type"],
            payload=act,
            status="PENDING_APPROVAL",
        )
        action_items.append(
            ActionItem(
                type=act["type"],
                delta_ppm=act.get("delta_ppm"),
                from_ppm=act.get("from_ppm"),
                to_ppm=act.get("to_ppm"),
                ml_each_stock_A_and_B=act.get("ml_each_stock_A_and_B"),
                reservoir_litres=act.get("reservoir_litres"),
                direction=act.get("direction"),
                note=act.get("note"),
                reason=act.get("reason"),
                status="PENDING_APPROVAL",
                action_id=act_id,
            )
        )

    action_report = ActionReport(
        actions=action_items,
        hold_nutrient_change=bool(plan_output.get("hold_nutrient_change", False)),
        recheck_hours=int(plan_output.get("recheck_hours", 48)),
        plant_recheck_hours=int(plan_output.get("plant_recheck_hours", 120)),
        requires_approval=True,
    )

    case_report = CaseReport(
        id=case_id,
        status=current_case_status,
        check_windows=CaseWindows(
            chemistry_hours_min=48,
            chemistry_hours_max=72,
            visual_days_min=5,
            visual_days_max=7,
        ),
    )

    provenance_report = ProvenanceReport(
        model_id="exp3_unified12" if is_onnx else "mock_model",
        version="1.0.0",
        onnx_path=str(ONNX_PATH.as_posix()),
        temperature=round(temp, 4),
        calibrated=True,
        timestamp=now_iso,
    )

    limits_report = LimitsReport(
        assumptions=[
            "Vision model estimates surface symptom patterns; it does NOT measure tissue or solution ion content.",
            "Bayesian likelihood scores represent evidence compatibility, not laboratory tissue analysis.",
            "Hydroponic stock dosing calculations assume standard A+B concentrate (101 ppm TDS per ml per 100L).",
            "Disease care suggestions are cultural sanitation guidelines and require agronomist confirmation.",
        ],
        cannot_replace_lab="This software does not replace an accredited ICP-OES leaf tissue test or pathogen culture plate.",
        warnings=quality_result["warnings"],
    )

    return ReportV1(
        version="v1",
        image_quality=quality_schema,
        disease=disease_report,
        nutrient=nutrient_report,
        environment=env_report,
        action=action_report,
        case=case_report,
        provenance=provenance_report,
        limits=limits_report,
    )
