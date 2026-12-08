"""Pydantic schemas for Hydroponics AI REST API and Report v1 specification."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------
# Report JSON v1 Sub-Schemas
# ---------------------------------------------------------


class ImageQualitySchema(BaseModel):
    passed: bool = Field(..., description="Whether image passed quality threshold")
    blur_score: float = Field(..., description="Laplacian variance sharpness metric")
    brightness: float = Field(..., description="Mean luminance (0-255)")
    contrast: float = Field(..., description="Luminance standard deviation")
    leaf_present_ratio: float = Field(..., description="Ratio of segmented leaf area (0.0 to 1.0)")
    foliage_ratio: Optional[float] = Field(None, description="Ratio of green/yellow plant foliage (0.0 to 1.0)")
    warnings: List[str] = Field(default_factory=list, description="Quality warnings if any")


class GuardrailReport(BaseModel):
    passed: bool = Field(..., description="Whether input passed tomato-leaf-only verification")
    is_plant: bool = Field(..., description="Whether plant foliage was detected")
    is_tomato_leaf: bool = Field(..., description="Whether foliage matches tomato leaf distribution")
    tomato_confidence: float = Field(0.0, description="Guardrail tomato-leaf confidence score (0.0 to 1.0)")
    prototype_similarity: float = Field(0.0, description="Cosine similarity to tomato embedding prototypes")
    reason: str = Field("", description="Human-readable pass/rejection explanation")


class CandidateScore(BaseModel):
    classification: str = Field(..., alias="class", description="Disease or health classification")
    prob: float = Field(..., description="Calibrated confidence (0.0 to 1.0)")

    class Config:
        populate_by_name = True


class DiseaseReport(BaseModel):
    name: Optional[str] = Field(None, description="Primary detected disease name, or None if healthy")
    confidence: float = Field(..., description="Confidence probability of primary disease (0.0 to 1.0)")
    is_disease: bool = Field(..., description="Whether disease priority threshold was reached")
    top3: List[CandidateScore] = Field(..., description="Top 3 predicted vision classes with calibrated probabilities")
    cure_steps: List[str] = Field(
        default_factory=list,
        description="Hydroponic cultural sanitation/pruning care steps (DRAFT - needs agronomist review)",
    )
    source_url: Optional[str] = Field(None, description="University extension / academic citation URL")
    disclaimer: str = Field(
        "DRAFT: Educational hydroponic cultural suggestions. Consult IPM specialist before treating.",
        description="Disclaimer on care recommendations",
    )


class NutrientSeverity(BaseModel):
    tier: str = Field(..., description="'mild', 'moderate', or 'severe'")
    affected_fraction: float = Field(..., description="Estimated symptomatic fraction of canopy (0.0 to 1.0)")
    index_0_100: int = Field(..., description="Scaled visual severity index (0 to 100)")


class NutrientReport(BaseModel):
    probability_pct: Dict[str, float] = Field(
        ..., description="Bayesian likelihood percentage across nutrient deficiency hypotheses"
    )
    top: str = Field(..., description="Most likely deficiency hypothesis or 'healthy'")
    runner_up: str = Field(..., description="Second most likely hypothesis")
    confidence: str = Field(..., description="Confidence band: 'high', 'medium', or 'low'")
    reasons: List[str] = Field(default_factory=list, description="Key evidence factors supporting top hypothesis")
    severity: NutrientSeverity = Field(..., description="Visual symptom severity metrics")
    strength_gap_pct: Optional[float] = Field(
        None, description="Percentage gap between stage target TDS and measured TDS"
    )
    estimate_label: str = Field(
        "ESTIMATE from an assumption-based rule model, not a direct measurement",
        description="Required estimate badge for all nutrient outputs",
    )


class SensorStatus(BaseModel):
    value: float = Field(..., description="Measured sensor value")
    status: str = Field(..., description="'ok', 'low', or 'high'")
    target_range: str = Field(..., description="Target range description")
    unit: str = Field(..., description="Measurement unit (e.g. ppm, pH, °C, %)")


class EnvironmentReport(BaseModel):
    sensors: Dict[str, SensorStatus] = Field(..., description="Individual sensor statuses")
    ppfd: Optional[float] = Field(
        None, description="Photosynthetic Photon Flux Density in umol/m^2/s (derived from lux)"
    )
    dli: Optional[float] = Field(
        None, description="Daily Light Integral in mol/m^2/day (derived from PPFD and 16h photoperiod)"
    )
    rules_fired: List[str] = Field(default_factory=list, description="Sensor rules triggered in nutrient engine")


class ActionItem(BaseModel):
    type: str = Field(..., description="Action type: RAISE_STRENGTH, PH_CORRECT, DILUTE, WARN, INSPECT_DISEASE, MONITOR")
    delta_ppm: Optional[float] = Field(None, description="TDS adjustment in ppm if applicable")
    from_ppm: Optional[float] = Field(None, description="Current solution TDS")
    to_ppm: Optional[float] = Field(None, description="Target post-dose TDS")
    ml_each_stock_A_and_B: Optional[float] = Field(None, description="Stock concentrate ml for each bottle (A and B)")
    reservoir_litres: Optional[float] = Field(None, description="Configured reservoir volume in litres")
    direction: Optional[str] = Field(None, description="UP or DOWN for pH adjustment")
    note: Optional[str] = Field(None, description="Action description or caution")
    reason: Optional[str] = Field(None, description="Direct rationale for action")
    status: str = Field("PENDING_APPROVAL", description="'PENDING_APPROVAL', 'APPROVED', or 'DISPATCHED'")
    action_id: Optional[int] = Field(None, description="Database action identifier for human approval")


class ActionReport(BaseModel):
    actions: List[ActionItem] = Field(..., description="List of proposed safety-bounded actions")
    hold_nutrient_change: bool = Field(..., description="Whether dosing is blocked due to pH or disease priority")
    recheck_hours: int = Field(48, description="Chemistry stabilization re-check window in hours")
    plant_recheck_hours: int = Field(120, description="Plant growth re-check window in hours (5-7 days)")
    requires_approval: bool = Field(True, description="L1 Autonomy invariant: dosing requires human approval")


class CaseWindows(BaseModel):
    chemistry_hours_min: int = Field(48, description="Minimum hours before chemistry recheck")
    chemistry_hours_max: int = Field(72, description="Maximum hours before chemistry recheck")
    visual_days_min: int = Field(5, description="Minimum days before new growth visual recheck")
    visual_days_max: int = Field(7, description="Maximum days before new growth visual recheck")


class CaseReport(BaseModel):
    id: str = Field(..., description="Unique case identifier")
    status: str = Field(..., description="Current case status (OPEN, WAIT, REEVALUATE, RESOLVED, etc.)")
    check_windows: CaseWindows = Field(default_factory=CaseWindows, description="Recommended follow-up windows")


class ProvenanceReport(BaseModel):
    model_id: str = Field("exp3_unified12", description="Model architecture identifier")
    version: str = Field("1.0.0", description="Pipeline schema version")
    onnx_path: str = Field("results/exp3_unified12/vision.onnx", description="Active vision ONNX model path")
    temperature: float = Field(0.3642, description="Optimal temperature scaling parameter")
    calibrated: bool = Field(True, description="Whether temperature scaling was applied")
    timestamp: str = Field(..., description="UTC ISO timestamp of analysis")


class LimitsReport(BaseModel):
    assumptions: List[str] = Field(
        default_factory=lambda: [
            "Vision model estimates surface symptom patterns; it does NOT measure tissue or solution ion content.",
            "Bayesian likelihood scores represent evidence compatibility, not laboratory tissue analysis.",
            "Hydroponic stock dosing calculations assume standard A+B concentrate (101 ppm TDS per ml per 100L).",
            "Disease care suggestions are cultural sanitation guidelines and require agronomist confirmation.",
        ],
        description="Explicit system boundaries and biological assumptions",
    )
    cannot_replace_lab: str = Field(
        "This software does not replace an accredited ICP-OES leaf tissue test or pathogen culture plate.",
        description="Clinical disclaimer",
    )
    warnings: List[str] = Field(default_factory=list, description="Context-specific warnings")


class ReportV1(BaseModel):
    version: str = Field("v1", description="Report schema version string")
    image_quality: ImageQualitySchema
    guardrail: Optional[GuardrailReport] = None
    disease: DiseaseReport
    nutrient: NutrientReport
    environment: EnvironmentReport
    action: ActionReport
    case: CaseReport
    provenance: ProvenanceReport
    limits: LimitsReport


# ---------------------------------------------------------
# Device Protocol Payloads
# ---------------------------------------------------------


class TelemetryPayload(BaseModel):
    device_id: str = Field("esp32_tower_01", description="Hardware device identifier")
    timestamp: str = Field(..., description="UTC ISO timestamp from device RTC")
    ph: float = Field(..., ge=0.0, le=14.0, description="Measured solution pH")
    tds: float = Field(..., ge=0.0, le=5000.0, description="Measured solution TDS in ppm")
    water_c: float = Field(..., ge=-10.0, le=60.0, description="Reservoir temperature in Celsius")
    air_c: float = Field(..., ge=-10.0, le=60.0, description="Canopy air temperature in Celsius")
    rh: float = Field(..., ge=0.0, le=100.0, description="Relative humidity in percent")
    lux: Optional[float] = Field(None, ge=0.0, description="Canopy illumination in lux")
    battery_v: Optional[float] = Field(None, description="Device supply voltage")


class CommandPayload(BaseModel):
    command_id: str = Field(..., description="Unique command identifier")
    action: str = Field(..., description="Command action type (e.g. RAISE_STRENGTH, PH_CORRECT)")
    pump_A_ml: float = Field(0.0, ge=0.0, description="Volume for pump A in ml")
    pump_B_ml: float = Field(0.0, ge=0.0, description="Volume for pump B in ml")
    duration_ms: int = Field(5000, description="Pump actuation duration in ms")
    reason: str = Field("", description="Safety rationale for the command")


class AckPayload(BaseModel):
    command_id: str = Field(..., description="Command identifier acknowledged")
    device_id: str = Field(..., description="Hardware device identifier")
    status: str = Field("OK", description="'OK' or 'ERROR'")
    duration_ms: int = Field(0, description="Actual execution duration in milliseconds")
    error_message: Optional[str] = Field(None, description="Error reason if execution failed")


class DoseEventPayload(BaseModel):
    device_id: str = Field(..., description="Hardware device identifier")
    command_id: Optional[str] = Field(None, description="Associated command ID if applicable")
    timestamp: str = Field(..., description="UTC ISO timestamp of dosing event")
    pump: str = Field(..., description="Actuated pump name (e.g. 'pump_A', 'pump_B', 'ph_down')")
    volume_ml: float = Field(..., ge=0.0, description="Actual volume dispensed in ml")
    duration_ms: int = Field(..., ge=0, description="Actuation duration in ms")
    status: str = Field("SUCCESS", description="Execution status")
