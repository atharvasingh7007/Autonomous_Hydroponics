# Hydroponics AI — Subsystem Implementation Status

**Status Date:** 2026-11-21  
**Target Environment:** Local Python 3.12 / Edge Server / Raspberry Pi  
**Active Vision Model:** `results/exp3_unified12/vision.onnx` (FP32 MobileNetV3-Small, 6.13 MB)  
**Optimal Calibration:** Temperature Scaling $T = 0.3642$ (`config/calibration.toml`)  
**Test Suite Status:** **82 / 82 tests passing (100%)**

---

## 1. Subsystem Verification Matrix

| Subsystem | Module / Path | Status | Verification Evidence |
| :--- | :--- | :--- | :--- |
| **Vision Model Training (Exp 3)** | `vision/train_vision.py` | **COMPLETE** | 97.61% Test Acc, 96.37% Macro-F1 across 12 classes (`results/exp3_unified12/test_metrics.json`) |
| **ONNX Export & Runtime** | `results/exp3_unified12/vision.onnx` | **COMPLETE** | 6.13 MB ONNX model verified with onnxruntime `CPUExecutionProvider` |
| **Temperature Calibration** | `vision/calibrate.py` | **COMPLETE** | $T=0.3642$, ECE improved from 0.2292 to 0.0072 (96.85% drop) |
| **Domain Shift Assessment (Exp 2)** | `vision/evaluate_domain_shift.py` | **COMPLETE** | 72.22% domain collapse documented (`results/exp2_domain_shift/`) |
| **Visual Robustness Stress Test** | `vision/robustness.py` | **COMPLETE** | Gaussian blur, brightness, contrast curves (`results/exp3_unified12/robustness_metrics.json`) |
| **Grad-CAM Saliency Maps** | `vision/gradcam.py` | **COMPLETE** | 12 class maps + grid generated (`results/exp3_unified12/gradcam/`) |
| **Vision Model Adapter** | `diagnosis/model_adapter.py` | **COMPLETE** | Maps 12 classes into `p_mg`, `p_healthy`, `p_disease`, `disease_name`, `top3` |
| **Empirical Training Priors** | `config/priors.toml` | **COMPLETE** | Extracted from training distribution (`mg: 0.037584`, `healthy: 0.084800`) |
| **Symptom Extraction & Quality Gate** | `vision/symptoms.py` | **COMPLETE** | Laplacian variance blur, brightness, contrast, leaf ratio, uniform yellow, interveinal, scorch, purple |
| **Bayesian Nutrient Intelligence** | `diagnosis/nutrient_engine.py` | **COMPLETE** | Multi-hypothesis likelihoods, leaf position weighting, sensor rules, severity index |
| **Cultural Disease Care Protocols** | `config/disease_care.toml` | **COMPLETE** | Non-chemical sanitation/airflow/pruning steps + university extension citations for all classes |
| **Case Management & Longitudinal SQLite** | `diagnosis/cases.py` | **COMPLETE** | SQLite tables (`cases`, `observations`, `actions`, `outcomes`, `telemetry`, `commands`, `dose_events`) |
| **Check Windows & Follow-up** | `diagnosis/cases.py` | **COMPLETE** | 48-72h chemistry check window, 5-7d visual new growth check window, delta calculation |
| **Report JSON v1 Schemas** | `api/schemas.py` | **COMPLETE** | Validated Pydantic models matching Report v1 specification |
| **Device Protocol JSON Schemas** | `protocol/*.schema.json` | **COMPLETE** | Exported JSON Schemas for telemetry, command, ack, dose-event, report_v1 |
| **Perception & Planning Pipeline** | `api/pipeline.py` | **COMPLETE** | End-to-end integration: Image -> ONNX -> Adapter -> Symptoms -> Nutrient Engine -> Action Plan -> Report v1 |
| **REST API Server** | `api/main.py` | **COMPLETE** | FastAPI app with OpenAPI docs, static dashboard mounting, upload size caps, X-Device-Key security |
| **Mock IoT Hardware Device** | `tools/mock_device.py` | **COMPLETE** | ESP32/Pi simulator, 5 scenario profiles, command execution, pump physics, ack, dose-events |
| **Test Split Samples Manifest** | `data/samples_manifest.json` | **COMPLETE** | 12 test-split samples with metadata and thumbnails for 1-click evaluation |
| **Static Web Dashboard** | `web/index.html`, `style.css`, `app.js` | **COMPLETE** | Vanilla HTML5/CSS3/ES6, local assets, 5 tabs (Analyze, Results, Cases, Report, About) |
| **One-Command Launcher** | `run_demo.ps1` | **COMPLETE** | Starts API + mock device, verifies health, launches browser, graceful Ctrl+C shutdown |
| **Full Unit & Integration Test Suite** | `tests/` | **COMPLETE** | 82/82 tests passing (100%) in `pytest tests/ -v` |

---

## 2. Safety Invariant Verification (Spec §11)

- [x] **L1 Human-in-the-Loop Autonomy:** Dosing actions are created with status `PENDING_APPROVAL`. Physical pumps never actuate until an operator clicks "Approve".
- [x] **Step Capping:** Single-dose additions are capped at `MAX_STEP_PPM = 100.0 ppm` to prevent root shock.
- [x] **Ceiling Safeguard:** Maximum solution concentration is restricted to `TDS_CEILING = 2500.0 ppm`.
- [x] **pH Priority Window:** If pH is outside 5.5 - 6.5, nutrient strength adjustments are placed on hold (`hold_nutrient_change = True`).
- [x] **Disease Priority:** When a pathogen is detected with high confidence, nutrient dosing is halted (`INSPECT_DISEASE`).
- [x] **No Direct Ion Claims:** All model likelihoods are prominently labeled with `"ESTIMATE from an assumption-based rule model, not a direct measurement"`.
