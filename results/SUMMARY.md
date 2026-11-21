# Hydroponics AI System — Results Summary

**Document status:** Generated automatically from script-produced metrics files.  
**Source files:** `results/decision_metrics.json` and `results/vision/vision_metrics.json`.  
**Hard rule:** Every metric and file size in this document was computed by automated evaluation pipelines. Zero numbers have been estimated or guessed.

---

## 1. Executive Summary & Showcase Status

| Subsystem | Model Architecture | Training Data | Evaluation Metric | Status / Honesty Note |
|---|---|---|---|---|
| **Decision Model** | Random Forest Regressor (300 trees) | **SYNTHETIC** grow-cycle simulator (`decision/sim_data.py`) | TDS Drop MAE: **4.6445 ppm**<br>pH Drift MAE: **0.0161** | **Demonstration only.** Physics is assumed. Non-linear trees beat stage mean but equal linear regression for pH. |
| **Vision Model** | MobileNetV3-Small (Transfer Learning) | PlantVillage Tomato (10 classes, 14,532 train / 3,628 val images) | Validation Accuracy: **0.9741 (97.41%)** | **Upper bound.** Same-source random stratified split. **Domain-shift NOT RUN.** |
| **Edge Deployment** | ONNX Runtime (`vision_int8.onnx`, `decision_rf.onnx`) | Standalone ONNX exports | On-device Pi Latency: **NOT MEASURED** | ONNX models verified standalone without external data files. Real Pi Zero 2 W benchmark pending. |

---

## 2. Decision Model Evaluation (**SYNTHETIC DATA**)

> ⚠️ **IMPORTANT HONESTY DISCLOSURE:**  
> The training data for this model was generated entirely by `decision/sim_data.py`. The simulator was written by us and its underlying physics (canopy logistic growth, temperature/light uptake scaling) is assumed. **This result demonstrates the end-to-end ML pipeline, data validation, and ONNX export. It does NOT prove efficacy on real physical tomato plants.**

### Cross-Validation Comparison (5-fold GroupKFold by grow cycle)
Evaluation is grouped strictly by grow cycle (40 cycles, 4000 daily records) so no cycle appears in both training and test folds:

| Model | Next-24h TDS Drop MAE (ppm) | TDS Drop $R^2$ | Next-24h pH Drift MAE | pH Drift $R^2$ |
|---|---|---|---|---|
| **`rule_engine (baseline.toml)`** | 11.8819 | 0.7627 | 0.0201 | 0.6061 |
| **`stage_mean (baseline)`** | 12.6440 | 0.7455 | 0.0203 | 0.5969 |
| **`linear regression`** | 5.9445 | 0.9470 | 0.0160 | 0.7498 |
| **`random forest`** | 4.6445 | 0.9646 | 0.0161 | 0.7477 |

### Honest Analysis:
1. **TDS Uptake Prediction:** The Random Forest (4.64 ppm MAE) clearly outperforms the empirical per-stage average (12.64 ppm) and the rule-engine baseline (11.88 ppm), reducing error by over 60%.
2. **pH Drift Prediction:** The Random Forest (0.0161 MAE) performs **virtually identically** to standard Linear Regression (0.0160 MAE). We do NOT claim that a complex tree-based model provides non-linear advantage for pH drift on this dataset.
3. **ONNX Export Precision:** Exported `decision_rf.onnx` tested with dynamic batch sizes; maximum absolute difference between scikit-learn and ONNX Runtime is **2.38e-05**.

### Policy Safety Demonstration (Spec §11 Invariants)
Sample outputs passing through `decision/policy.py` bounded target logic (stage baseline ± 300 ppm authority cap, 2500 ppm ceiling, 100 ppm/step cap):

| Stage | Current TDS | Predicted 24h Drop | Bounded Target TDS | Step Dose (25 L Reservoir) |
|---|---|---|---|---|
| seedling | 520 ppm | 3.1 ppm | 502 ppm | 0.0 ml |
| flowering_fruiting | 1000 ppm | 71.9 ppm | 1036 ppm | 8.9 ml |
| seedling | 482 ppm | 6.6 ppm | 503 ppm | 5.2 ml |

---

## 3. Vision Model Evaluation (**SAME-SOURCE SPLIT — UPPER BOUND**)

> ⚠️ **SPLIT & DOMAIN WARNING:**  
> Validation accuracy is evaluated on a random stratified split of the PlantVillage tomato subset. Because PlantVillage contains multiple photographs of the identical leaf under identical lab illumination, **this validation accuracy represents a theoretical upper bound, not field accuracy**.  
> **Domain-shift testing on external real-world datasets has NOT been run.**

- **Architecture:** MobileNetV3-Small (transfer learning: head trained first, then top 4 blocks fine-tuned with AdamW).
- **Validation Dataset:** 3,628 images across 10 tomato classes.
- **Overall Validation Accuracy:** **0.9741 (97.41%)**
- **Domain-Shift Accuracy:** **NOT RUN**

### Per-Class Validation Performance:

| Class Name | Precision | Recall | F1-Score | Support ($n$) |
|---|---|---|---|---|
| `Tomato___Bacterial_spot` | 0.9883 | 0.9929 | 0.9906 | 425 |
| `Tomato___Early_blight` | 0.9834 | 0.8900 | 0.9344 | 200 |
| `Tomato___Late_blight` | 0.9620 | 0.9974 | 0.9794 | 381 |
| `Tomato___Leaf_Mold` | 1.0000 | 0.9474 | 0.9730 | 190 |
| `Tomato___Septoria_leaf_spot` | 0.9745 | 0.9718 | 0.9731 | 354 |
| `Tomato___Spider_mites Two-spotted_spider_mite` | 0.9714 | 0.9134 | 0.9415 | 335 |
| `Tomato___Target_Spot` | 0.8750 | 0.9500 | 0.9110 | 280 |
| `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | 0.9991 | 0.9972 | 0.9981 | 1071 |
| `Tomato___Tomato_mosaic_virus` | 1.0000 | 0.9730 | 0.9863 | 74 |
| `Tomato___healthy` | 0.9578 | 1.0000 | 0.9785 | 318 |
| `macro avg` | 0.9712 | 0.9633 | 0.9666 | 3628 |
| `weighted avg` | 0.9750 | 0.9741 | 0.9741 | 3628 |

### Standalone Inference Verification:
- Both `results/vision/vision.onnx` and `results/vision/vision_int8.onnx` have been verified to load and infer standalone with **zero auxiliary files** (leftover `.data` files eliminated).
- Validated via `vision/infer_vision.py` on real test leaf images.

---

## 4. Model Artifacts & Edge Deployment Architecture

All model binaries are stored in the repo and verified ready for edge integration:

| Model File | Description | Size (Bytes) | Size (MB) | Deployment Target |
|---|---|---|---|---|
| `decision_rf.joblib` | Decision Random Forest (scikit-learn) | 33,652,409 bytes | 32.09 MB | Verified present |
| `decision_rf.onnx` | Decision Random Forest (ONNX fp32) | 19,246,320 bytes | 18.35 MB | Verified present |
| `vision_best.pt` | Vision MobileNetV3-Small (PyTorch weights) | 6,247,231 bytes | 5.96 MB | Verified present |
| `vision.onnx` | Vision MobileNetV3-Small (ONNX fp32) | 6,122,039 bytes | 5.84 MB | Verified present |
| `vision_int8.onnx` | Vision MobileNetV3-Small (ONNX int8 quantized) | 1,699,725 bytes | 1.62 MB | Verified present |

### How the Raspberry Pi Zero 2 W Will Use These Models:
In Phase 4/5 (spec §9 and §12), the Rust daemon (`pi-daemon`) runs on the Raspberry Pi Zero 2 W:
1. **Hourly Vision Cycle:**
   - Pi camera takes a canopy picture.
   - Preprocessed to 224×224 normalized RGB tensor matching `vision/infer_vision.py` byte-for-byte.
   - Evaluated using `vision_int8.onnx` (1.62 MB) via ONNX Runtime Rust bindings (`ort`).
   - Classic CV canopy segmentation (`vision/canopy.py`) calculates `canopy_ratio`, `green_ratio`, and `yellow_share`.
2. **Daily Dosing Decision Cycle:**
   - Daily telemetry (water TDS, pH, water temp, air temp, humidity, light DLI, canopy area, stage) is assembled into the 13-feature vector.
   - Evaluated by `decision_rf.onnx` (18.35 MB) to forecast next-24h TDS uptake and pH drift.
   - Output target is clamped by `policy.py` safety invariants (spec §11).
   - ESP32 executes bounded pump dosing over UART; AI never directly commands raw pump GPIOs.
3. **On-Device Pi Latency:**
   - **NOT MEASURED.** Colab CPU runs take ~10–30 ms, but actual Raspberry Pi Zero 2 W ARM Cortex-A53 benchmarks have not been performed yet.

---

## 5. What Is Missing (Honest Roadmap)

To transition from the current showcase AI prototype to production hydroponic hardware, the following 4 items must be completed:

1. **Domain-Shift Vision Evaluation:**
   - Benchmark the vision model against the [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) dataset or real greenhouse images. Field accuracy is expected to drop significantly compared to the 97.41% lab upper bound.
2. **Real Tower Sensor Logs (`logs.csv`):**
   - The decision pipeline has schema and range validators ready (`decision/data_loader.py`), but no real physical tower logs exist yet. Real grow cycles must replace `decision/sim_data.py`.
3. **On-Device Pi Zero 2 W Latency & Memory Benchmark:**
   - Run `vision/latency_check.py` on physical Raspberry Pi Zero 2 W hardware to measure true inference latency, thermals, and RAM consumption under memory constraints (512 MB shared RAM).
4. **Real Tower Images Under Production Lighting:**
   - Images in PlantVillage are isolated leaves on gray/white paper. Real camera images from inside the vertical tower under LED grow lights will require domain adaptation or fine-tuning with local tower camera data.
