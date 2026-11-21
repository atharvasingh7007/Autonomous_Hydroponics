# Hydroponics AI — Evaluator Demonstration Walkthrough Script

This guide provides a step-by-step evaluation procedure for demonstrating the real trained machine learning models, Bayesian nutrient intelligence, and L1 IoT hardware control.

---

## Prerequisites & Launch

1. Open PowerShell and run the one-command launcher:
   ```powershell
   .\run_demo.ps1
   ```
2. The launcher will automatically:
   - Verify `results/exp3_unified12/vision.onnx` (6.13 MB) and optimal temperature $T=0.3642$.
   - Start the FastAPI backend on `http://localhost:8000`.
   - Start the IoT Mock Device simulator (`tools/mock_device.py`).
   - Launch your web browser to `http://localhost:8000`.

---

## Scenario 1: Healthy Tomato Leaf under Balanced Conditions

### Objective
Demonstrate baseline recognition of healthy foliage with no false-positive pathogen detections and no unneeded chemical dosing.

### Steps
1. Navigate to the **Analyze Plant** tab.
2. In the **1-Click Verified Evaluation Samples** carousel, click the **Healthy** leaf card (`pv_0cf461cf_image (1442).JPG`).
3. Notice that:
   - Crop Stage automatically defaults to `Vegetative (Target TDS: 750 ppm)`.
   - Leaf Position defaults to `All / Whole Canopy`.
   - Live telemetry reads normal target levels (pH ~6.0, TDS ~750 ppm).
4. Click **"Run Multi-Modal Diagnosis"**.
5. The view automatically transitions to the **Diagnosis & Plan** tab:
   - **Quality Gate:** Green checkmark (`Passed`, Laplacian Sharpness > 200).
   - **Vision Perception:** Calibrated Probability for `healthy` is **~99.9%**.
   - **Nutrient Likelihood:** `healthy` is the top hypothesis with **High Confidence**.
   - **Action Plan:** Type is `MONITOR` ("No safe action justified yet. Plant healthy. Maintain schedule.").
   - **Safety Invariant:** No dosing commands proposed.

---

## Scenario 2: Magnesium Deficiency with Low TDS & High pH (L1 Human Approval)

### Objective
Demonstrate multi-modal sensor + vision fusion, bounded safety-capped dosing calculations, and **L1 Human-in-the-Loop autonomy**.

### Steps
1. Navigate to the **Analyze Plant** tab.
2. In the **Simulate IoT Hardware Scenarios** section on the right, click **"Low TDS (Depleted)"**.
   - The simulated reservoir TDS drops to **~480 ppm** (below the 750 ppm stage target).
3. In the sample carousel, click the **Magnesium Deficiency** sample (`mendeley_01ad1f89_Magnesium Deficiency_51.jpg`).
   - Leaf Position automatically selects `Lower / Older Leaves` (since Mg is mobile and chlorosis begins on older leaves).
4. Click **"Run Multi-Modal Diagnosis"**.
5. In the **Diagnosis & Plan** tab, observe:
   - **Vision Perception:** Real ONNX model predicts `Magnesium_Deficiency` with **>98% calibrated confidence**.
   - **Nutrient Engine:** `Mg` deficiency is diagnosed as the top hypothesis. Key evidence lists `image:Mg model`, `symptom:interveinal`, and `position:old`.
   - **Safety Invariant Enforced:**
     - Proposed Action: `RAISE_STRENGTH`.
     - Target adjustment: +100 ppm (bounded by the **100 ppm step cap** to protect root osmotic pressure).
     - Calculated stock requirement: **99.0 ml each** of Stock A and Stock B for the 100L reservoir.
     - Dosing is marked `PENDING_APPROVAL`. Physical pumps have NOT moved.
6. **L1 Human Approval Step:**
   - Click the blue **"Approve & Queue Dose"** button on the action card.
   - A modal confirms command dispatch: `Command queued for ESP32/Pi execution!`
   - The button label updates to **"✓ Approved & Queued"**.
7. **Observe IoT Hardware Actuation:**
   - Look at your PowerShell terminal running `run_demo.ps1`.
   - You will see the mock hardware controller log:
     ```text
     [esp32_tower_01] >>> RECEIVED COMMAND: RAISE_STRENGTH (ID: cmd_...)
     [esp32_tower_01] [PUMP] Dispensed 99.0 ml Stock A and 99.0 ml Stock B.
     [esp32_tower_01] TDS increased by 99.9 ppm -> New TDS: 585.0 ppm
     [esp32_tower_01] Acknowledged command cmd_... (Status: OK)
     ```
   - In the web app, notice the Live Telemetry TDS immediately increases!

---

## Scenario 3: Late Blight Pathogen Incursion (Disease Priority Override)

### Objective
Demonstrate the fundamental agricultural safety rule: **Nutrient additions must never be used to treat or mask pathogen outbreaks.**

### Steps
1. Navigate to the **Analyze Plant** tab.
2. In the sample carousel, click **Late Blight** (`mendeley_0a8605a3_Late Blight_37.jpg`).
3. Set Crop Stage to `Flowering / Fruiting`.
4. Click **"Run Multi-Modal Diagnosis"**.
5. In the **Diagnosis & Plan** tab, observe:
   - **Vision Perception:** Detects `Late_blight` with **>99% calibrated confidence**.
   - **Disease Priority Override:**
     - Header displays red badge: `PATHOGEN DETECTED`.
     - Nutrient dosing is **strictly halted**: `Hold Nutrient Change: True`.
     - An expandable **Hydroponic Cultural Care Protocol** appears with a prominent disclaimer:
       `DRAFT — REQUIRES HUMAN AGRONOMIST REVIEW`.
     - 5 non-chemical sanitation, airflow, and pruning steps are listed:
       1. Safely remove and bag heavily infected leaves outside the greenhouse.
       2. Raise canopy temperature above 24°C and lower relative humidity below 60%.
       3. Sanitize reservoir plumbing with agricultural peroxide (H2O2) during changeover.
       4. Prevent foliage wetting from cooling pad aerosols or condensation drips.
       5. Clean irrigation channels and drippers.
     - University extension citation link: Penn State Extension Tomato Late Blight Guide.
   - Action item is strictly `INSPECT_DISEASE` ("Late_blight: inspect and treat the plant. Nutrient dosing does not treat disease.").

---

## Scenario 4: Longitudinal Case Tracking & Follow-up

### Objective
Demonstrate case creation, 48-72h chemistry checks, and 5-7d visual new growth re-checks.

### Steps
1. Click the **Cases & Follow-up** tab in the top navigation bar.
2. View the table of all recorded plant health cases.
3. Find your recent case from Scenario 2.
4. Click **"Upload Re-check"**.
5. Select a follow-up image (e.g. a recovered healthy leaf).
6. Click **"Run Follow-Up Evaluation"**.
7. The system evaluates:
   - Symptoms delta ($\Delta$ affected fraction).
   - Solution chemistry achievement.
   - Outcome: Transitions case status to `RESOLVED` or `HOLD_AND_RECHECK`.

---

## Scenario 5: Reviewing the Model Report & Visual Artifacts

### Objective
Inspect the underlying empirical benchmarks and visual artifacts proving real model execution.

### Steps
1. Click the **Model Report** tab.
2. Inspect the headline metrics tiles:
   - **97.61% Test Accuracy** (Exp 3 Unified-12).
   - **96.37% Macro-F1** across all 12 classes.
   - **72.22% Accuracy Drop** (Domain collapse from Exp 2).
   - **96.85% ECE reduction** from temperature scaling ($T=0.3642$).
3. Inspect the 4 embedded high-resolution visual evaluation artifacts:
   - Exp 3 Confusion Matrix.
   - Temperature Calibration Reliability Diagram.
   - Visual Robustness Degradation Chart (blur, brightness, contrast stress curves).
   - Grad-CAM 12-Class Saliency Grid (showing convolutional feature localization).
4. Scroll through the complete rendered `MODEL_REPORT.md` below.
