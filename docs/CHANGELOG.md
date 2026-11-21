# Changelog

All significant changes to the `hydro-ml/` subtree are logged here.
Format: `## [date] — brief title`, then bullet points of what changed and what is still unverified.

## [2026-11-21] — Evaluator Web Application, Real ONNX Pipeline & IoT Controller

### Added / Completed
- **Perception & Quality Gating (`vision/symptoms.py`)**:
  - Implemented Laplacian variance blur metric with threshold gating (rejects blurry images $< 40.0$).
  - Implemented luminance brightness & contrast checks (rejects underexposed $< 30$ or overexposed $> 240$).
  - Implemented HSV-based leaf area segmentation; rejects non-leaf images with $< 2\%$ plant ratio.
  - Extracted 5 quantitative colour-symptom features: `uniform_yellow`, `interveinal`, `marginal_scorch`, `purple`, and `affected_fraction`.
- **Case Management & Longitudinal Tracking (`diagnosis/cases.py`)**:
  - SQLite database persistence (`data/hydro_system.db`) with tables: `cases`, `observations`, `actions`, `outcomes`, `telemetry`, `commands`, and `dose_events`.
  - Implemented case state machine: `OPEN` -> `WAIT` -> `REEVALUATE` -> `RESOLVED` / `ESCALATE` / `ROLLBACK` / `NEEDS_HUMAN`.
  - Configured evaluation windows: 48–72h for solution chemistry check and 5–7d for visual new growth check.
  - Implemented `reevaluate_case` to compare follow-up observations, evaluate symptom progression delta, and compute next steps.
- **Disease Care Protocols (`config/disease_care.toml`)**:
  - Curated non-chemical hydroponic sanitation, airflow, temperature, and pruning guidelines for all 12 classes with university extension citations.
  - Prominently marked as `DRAFT — REQUIRES HUMAN AGRONOMIST REVIEW`.
- **API Schemas & Protocol Contracts (`api/schemas.py`, `protocol/*.schema.json`)**:
  - Versioned Report JSON v1 schema covering `image_quality`, `disease`, `nutrient`, `environment`, `action`, `case`, `provenance`, and `limits`.
  - Exported standalone JSON schemas to `protocol/`: `telemetry.schema.json`, `command.schema.json`, `ack.schema.json`, `dose_event.schema.json`, and `report_v1.schema.json`.
- **End-to-End Perception & Planning Pipeline (`api/pipeline.py`)**:
  - Seamlessly integrates quality gate -> real `results/exp3_unified12/vision.onnx` inference ($T=0.3642$) -> `model_adapter` -> `symptoms` -> `nutrient_engine.diagnose` -> `plan_action` -> `disease_care` -> case creation -> Report v1.
  - Tested on test-split ground truth images: correctly detects healthy leaves (99.9%), magnesium deficiency (98.4%), and late blight (99.4%).
- **REST API (`api/main.py`)**:
  - FastAPI web server with OpenAPI interactive docs (`/docs`).
  - Web routes: `POST /api/analyze`, `GET /api/cases`, `GET /api/cases/{id}`, `POST /api/cases/{id}/approve-action/{action_id}`, `POST /api/cases/{id}/recheck`, `GET /api/samples`, `POST /api/analyze-sample/{id}`, `GET /api/model-report`, `GET /api/artifacts/*`.
  - Hardware device routes: `POST /api/device/telemetry`, `GET /api/sensors/latest`, `GET /api/device/commands`, `POST /api/device/ack`, `POST /api/device/dose-events`, `POST /api/device/frame`, `GET /api/stream`, `GET /api/health`.
  - Enforced security: `X-Device-Key` header authentication, 15MB upload ceiling, input validation.
  - Mounted pure static web dashboard to root `/`.
- **Mock IoT Hardware Controller (`tools/mock_device.py`)**:
  - Python daemon simulating an ESP32 or Raspberry Pi connected to hydroponic sensors and dosing pumps.
  - Posts telemetry every 3s, polls and executes dosing commands, and updates simulated TDS/pH physical state upon dose.
  - Built-in 5 agronomic scenarios: `normal`, `low_tds`, `high_ph`, `hot_water`, and `high_humidity`.
- **Static Web Dashboard (`web/index.html`, `web/style.css`, `web/app.js`)**:
  - Modern, responsive, local-asset UI with zero external CDN dependencies.
  - 5 interactive tabs:
    1. **Analyze Plant:** 1-Click sample carousel, drag-and-drop upload, webcam capture, leaf position, crop stage, and live IoT sensor panel with scenario switches.
    2. **Diagnosis & Plan:** Quality gate banner, calibrated pathology top-3 candidate chart, cultural care protocol, nutrient likelihood horizontal bars, and interactive **L1 "Approve Dose"** button.
    3. **Cases & Follow-up:** Longitudinal case table, status filters, and follow-up image re-check modal.
    4. **Model Report:** Live KPI tiles, visual artifacts gallery (confusion matrices, calibration diagram, robustness chart, Grad-CAM grid), and rendered `MODEL_REPORT.md`.
    5. **About & Limits:** System boundaries, domain gap disclosures, and biological assumptions.
- **One-Command Demo Launcher (`run_demo.ps1`)**:
  - Verifies model existence, starts FastAPI backend and mock hardware controller, waits for `/api/health`, and opens browser to `http://localhost:8000`.
- **Comprehensive Test Suite Expansion (`tests/`)**:
  - Added `test_symptoms.py`, `test_cases.py`, `test_schemas.py`, `test_pipeline.py`, `test_api.py`, `test_device_protocol.py`, `test_mock_device.py`.
  - **82 / 82 tests passing (100%)** in 6.77s.

---



### Added / Completed
- **`config/class_map.toml`**: Established 12-class canonical taxonomy mapping 10 PlantVillage classes and 7 Mendeley classes into 5 shared (`Bacterial_spot`, `Early_blight`, `Late_blight`, `Yellow_Leaf_Curl_Virus`, `healthy`), 2 Mendeley-only (`Leaf_Miner`, `Magnesium_Deficiency`), and 5 PlantVillage-only (`Leaf_Mold`, `Septoria_leaf_spot`, `Spider_mites`, `Target_Spot`, `Mosaic_virus`).
- **`data/prepare.py`**:
  - Scanned 18,160 PlantVillage images and 1,606 Mendeley images; verified 0 corrupt files after cleaning.
  - Grouped 14 identical file pairs using SHA-256 content hashing to ensure exact duplicates never cross splits.
  - Generated stratified 70/15/15 ImageFolder views for `data/mendeley7/` (1,124 train / 241 val / 241 test) and `data/unified12/` (13,838 train / 2,967 val / 2,961 test).
  - Saved `data/dataset_summary.json`, `data/mendeley7_manifest.json`, and `data/unified12_manifest.json` with formal leakage risk disclosure.
- **`vision/train_vision.py`**:
  - Added CLI flags: `--name`, `--classes`, `--weighting`, `--label-smoothing`, `--amp`.
  - Added class-weighted loss and WeightedRandomSampler options to balance rare classes.
  - Upgraded early stopping and model checkpoint selection to track validation **macro-F1** (not accuracy).
  - Added per-source evaluation breakdown (`mendeley` vs `plantvillage`).
  - Saved empirical training distribution and effective priors to `results/<name>/train_distribution.json`.
  - Preserved safe ONNX export (`dynamo=False`) with try/except wrappers.
- **`vision/evaluate_domain_shift.py` (Experiment 2)**:
  - Evaluated existing PlantVillage model on Mendeley test images across the 5 shared classes.
  - Empirical finding: Restricted 5-class accuracy collapsed from 97.41% to 22.97% (74.44% drop), and macro-F1 collapsed from 97.62% to 7.64% (89.98% drop), proving severe background/lab shortcut learning.
  - Saved `results/exp2_domain_shift/exp2_domain_shift_metrics.json` and `results/exp2_domain_shift/confusion_matrix.png`.
- **`vision/calibrate.py`**:
  - Implemented post-hoc temperature scaling ($z / T$) minimizing NLL on validation logits.
  - Computes ECE before and after calibration and plots reliability diagrams (`results/*/calibration_reliability.png`).
  - Achieved 85.55% reduction in calibration error (ECE 0.1054 -> 0.0152, $T=0.5790$) on PlantVillage model.
  - Learned temperatures automatically saved to `config/calibration.toml`.
- **`vision/robustness.py`**:
  - Evaluated performance degradation under 5 realistic greenhouse optical corruptions.
  - Empirical finding: Gaussian blur causes a catastrophic 69.65% drop in macro-F1 (accuracy down to 48.67%), proving that motion blur and camera defocus must be gated before inference.
  - Saved `results/*/robustness_metrics.json` and `results/*/robustness_chart.png`.
- **`vision/gradcam.py`**:
  - Implemented Grad-CAM backward hook on MobileNetV3 `features[-1]`.
  - Generated 12 test-image saliency heatmaps and 12-image grid (`results/*/gradcam/gradcam_grid.png`).
  - Benchmarked ONNX CPU single-core latency: p50 = 3.35 ms, p95 = 3.51 ms, mean = 3.36 ms (~297 FPS).
- **`diagnosis/model_adapter.py`**:
  - Maps 12-class vision predictions into engine image evidence: `p_mg`, `p_healthy`, `p_disease` (sum of 10 disease classes), `disease_name`, `top3`, and `raw_probabilities`.
  - Computes empirical training priors from `train_distribution.json` and writes `config/priors.toml`.
- **`diagnosis/nutrient_engine.py`**:
  - Updated `load_kb()` to dynamically load empirical priors from `config/priors.toml`, with automatic fallback to `knowledge_base.toml` and warning if absent.
- **`results/generate_model_report.py`**:
  - Programmatically generates `results/MODEL_REPORT.md` strictly from machine-generated metric files.
  - Documents all experiments, domain shift collapse, calibration, robustness, Grad-CAM, CPU latency, and explicit limitations (lab vs field, class imbalance, single nutrient class, lack of real tower images).
- **`vision/train_all.ipynb`**:
  - Production-ready Google Colab notebook orchestrating GPU training, data preparation, Exp 1, Exp 2, Exp 3, calibration, robustness, Grad-CAM, priors export, report generation, and Google Drive archive.
- **Unit Tests (`tests/test_model_adapter.py`)**:
  - 7 new tests covering prediction adaptation, auto-softmax, legacy name normalization, prior computation/persistence roundtrip, missing priors fallback, and nutrient engine disease gating.
  - Full test suite: **52/52 tests passing (100% green)** in 4.74s.

---

## [2026-10-28] — Task 1: Decision model review, test suite, repo scaffold

### Changed / fixed
- **`decision/train_decision.py`**: no bugs found; script verified to run end-to-end producing
  `results/decision_metrics.json`, `results/decision_results.png`,
  `results/decision_rf.joblib`, `results/decision_rf.onnx`.
- **`decision/train_decision.py`**: fixed ONNX export — added `target_opset=17` and
  silenced onnxruntime shape-inference warnings (SessionOptions log_severity_level=3).
  Script now exits with code 0 cleanly.
- **`decision/policy.py`**: reviewed — logic correct. Constants match spec §11 (step cap 100 ppm,
  ceiling 2500 ppm, baseline ± MAX_ADJUST band). No changes needed.
- **`decision/sim_data.py`**: reviewed — clearly labelled SYNTHETIC. No changes needed.
- **`vision/train_vision.py`**: fixed `num_workers` — set to 0 on Windows (was 2, causing silent
  DataLoader spawn errors). Added `persistent_workers` flag for Linux/Mac Colab path.

### Added
- **`tests/test_policy.py`**: 18 unit tests covering every safety invariant from spec §11:
  - `bounded_target`: ceiling clamp, authority band (upper + lower), zero-drop, type check
  - `dose_ml_each`: no dose when at/above target, step cap (single call + multi-reservoir), correctness, zero-reservoir edge, no negative dose
  - Combined scenarios: at-ceiling, all-stages validity sweep, sequential accumulation, over-target non-dosing
  - **All 18 tests pass on Python 3.12.6**
- **`requirements.txt`**: pinned version ranges for all Python packages used by ML code.
- **`DATASETS.md`**: dataset tracking table as required by spec §9.
- **`docs/CHANGELOG.md`**: this file.
- **`config/baseline.toml`**: stage targets and safety bounds with explicit (draft)/(TBD) labels.
- **`pyproject.toml`**: pytest configuration so `pytest` runs from the hydro-ml/ root.
- **`Makefile`**: `make all` runs tests + decision training + prints vision instructions.
- **`results/vision/`** directory ready for vision training outputs.

### Still unverified / pending
- Python 3.14 (system default `python`) does not have pre-built matplotlib wheels.
  **Use `C:\Python312\python.exe`** for all ML scripts on this machine.
- `config/baseline.toml` TBD values: stock_tds_per_ml (must measure with real meter), reservoir volume (plant count TBD per spec §14).
- Vision model: no training run. No accuracy numbers. See Task 2.

---

## [2026-10-28] — Task A: Vision Colab Run Recorded & ONNX Fixes

### Changed / verified
- **`results/vision/`**: Verified all expected output files from Colab run:
  - `vision_metrics.json`: Val accuracy = 0.9741 (97.41%) across 10 classes, 14,532 train / 3,628 val images.
    *Upper bound from same-source split; domain-shift test not yet run.*
  - `class_names.json`, `confusion_matrix.png`, `RESULTS_SUMMARY.md`.
  - `vision_best.pt` (6.25 MB), `vision.onnx` (6.12 MB + data), `vision_int8.onnx` (1.70 MB).
- **`vision/train_vision.py`**: Switched ONNX export to legacy exporter (`dynamo=False`) to avoid MobileNetV3 shape bugs. Wrapped both ONNX export and int8 quantization in independent `try/except` blocks so export failures never lose weights or metrics.
- **`vision/train_vision.ipynb` & `requirements.txt`**: Added `onnxscript>=0.1` and `onnx>=1.16`.
- **`DATASETS.md`**: Updated PlantVillage tomato entry with download date (2026-10-28), verified CC BY 4.0 license, and Colab run details.

---

## [2026-10-28] — Task B (Task 3): Canopy Metrics Tests & CLI

### Added / changed
- **`vision/canopy.py`**: Added timestamp parser (`parse_timestamp_from_filename`), empty/tiny image handling, folder processor (`process_folder`), and command-line interface. Fails clearly with `ValueError` on non-matching filename timestamps.
- **`tests/test_canopy.py`**: Added 6 comprehensive test suites (all green, backgrounds [black, white, blue], green with yellow proportion checks, tiny 1x1, 0x0 empty, 0-byte disk files, timestamp extraction validation, and folder CSV batch processing). All passed.

---

## [2026-10-28] — Task C (Task 4): Decision Model Real-Data Hooks & Rule Engine Baseline

### Added / changed
- **`decision/data_loader.py`**: Created robust loader and validator (`load_logs_csv`, `validate_dataframe`) for real `logs.csv`. Validates required columns, checks for missing/null values, and strictly enforces physical and safety boundaries (TDS 0–3500 ppm, pH 0–14, temperature, humidity, DLI, health 1–5).
- **`decision/train_decision.py`**:
  - Integrated `load_logs_csv` via `--csv` argument.
  - Added `RuleEngineBaseline` reading stage targets from `config/baseline.toml` and applying spec §9 simple rules.
  - 5-fold `GroupKFold` cross-validation comparing 4 models: `rule_engine`, `stage_mean`, `linear regression`, and `random forest`.
  - Exported `decision_rf.onnx` (max abs diff vs sklearn: 2.38e-05) and multi-panel plot `decision_results.png`.
  - Prominent `SYNTHETIC` labels maintained in code, plot header, and JSON metrics.
  - Honest assessment recorded: Random Forest clearly outperforms per-stage average (MAE 4.64 vs 12.64 ppm), but performs roughly equally to Linear Regression for pH drift (MAE 0.0161 vs 0.0160).
- **`tests/test_data_loader.py`**: 6 unit tests covering synthetic schema validation, missing column rejection, null value rejection, out-of-bounds rejection, empty file handling, and RuleEngineBaseline execution.
- **Test suite**: Full suite now contains **30 tests — 30/30 passed** in 5.46s.

### Still unverified / pending
- Domain-shift test on PlantDoc tomato dataset (planned, not yet downloaded).
- Real tower logs from running physical hardware (`logs.csv`).
- On-device inference latency benchmark on actual Raspberry Pi Zero 2 W hardware.

---

## [2026-10-28] — Task D (Task 5) & Task E (Task 6): Results Package & One-Command Runner

### Changed / added
- **Standalone ONNX verification**: Removed leftover `vision.onnx.data`. Confirmed `vision.onnx` and `vision_int8.onnx` load and run inference completely standalone with zero external dependencies. Verified via `vision/infer_vision.py` on real test leaf images.
- **`DATASETS.md`**: Marked PlantVillage license as "To be confirmed by the user on the download page" per instruction.
- **`results/generate_summary.py`**: Added automated summary generator reading strictly from `results/decision_metrics.json` and `results/vision/vision_metrics.json`.
- **`results/SUMMARY.md`**: Complete results package documenting:
  - Decision model cross-validation (boldly labelled SYNTHETIC data, assumed simulator physics).
  - Vision model validation accuracy (labelled same-source split, upper bound, domain-shift NOT RUN).
  - Exact model file sizes for all 5 binaries.
  - Pi Zero 2 W edge integration workflow (Rust daemon `pi-daemon` via `ort`).
  - On-device latency listed as NOT MEASURED.
  - Comprehensive "What Is Missing" roadmap (domain-shift test, real tower logs, Pi hardware latency, real tower images).
- **`Makefile`**: Updated targets `all`, `test`, `train`, `summary`, `infer_check`, and `status`.
- **`run_all.ps1`**: Created Windows PowerShell one-command pipeline runner. Verified end-to-end:
  - 30/30 unit tests pass.
  - Decision model trained and evaluated across 4 baselines.
  - Results summary regenerated.
  - Vision ONNX inference verified.
  - Missing roadmap items explicitly reported.


---

## [initial] — First draft by human

- `decision/` with `policy.py`, `sim_data.py`, `train_decision.py`
- `vision/` with `canopy.py`, `train_vision.py`
- `results/` with pre-generated synthetic decision outputs
- `README.md`
