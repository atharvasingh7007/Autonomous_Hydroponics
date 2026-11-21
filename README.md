# Hydroponics AI: Nutrient Intelligence, Decision & Vision Pipeline

End-to-end software intelligence system for hydroponic tomato towers:
1. **Decision Model (`decision/`)**: Random Forest + safety-bounded dosing policy predicting 24h nutrient uptake (TDS drop) and pH drift.
2. **Vision Model (`vision/`)**: MobileNetV3-Small classifier spanning 12 canonical classes (PlantVillage + Mendeley), ONNX export, calibration, and Grad-CAM.
3. **Nutrient & Disease Engine (`diagnosis/`)**: Probabilistic rule engine and model adapter combining vision evidence, symptoms, leaf position, and EC/pH sensors.

| Component | Target / Task | Status | Output Artifacts |
|---|---|---|---|
| Random Forest (`decision/`) | Predict 24h TDS uptake & pH drift, calculate bounded dose | Validated on simulator baseline | `results/decision_rf.onnx`, `results/decision_metrics.json` |
| PlantVillage Vision (`vision/`) | 10-class pathology classifier | Trained & Calibrated | `results/vision/vision.onnx`, `results/vision/calibration_metrics.json` |
| Exp 1: Mendeley-7 (`vision/`) | 7-class Mendeley classifier (includes Mg deficiency) | Colab notebook ready | `vision/train_all.ipynb` (Cell 6) |
| Exp 2: Domain Shift (`vision/`) | PlantVillage model evaluated on Mendeley test split | **Completed & Evaluated** | `results/exp2_domain_shift/` (74.4% accuracy drop) |
| Exp 3: Unified-12 (`vision/`) | 12-class combined model with class-weighted loss | Colab notebook ready | `vision/train_all.ipynb` (Cell 8) |
| Vision Adapter (`diagnosis/`) | Maps 12-class probs to `p_mg`, `p_healthy`, `p_disease` | Tested & Integrated | `diagnosis/model_adapter.py`, `config/priors.toml` |
| Model Report (`results/`) | Markdown audit report generated from empirical metrics | **Generated** | `results/MODEL_REPORT.md` |

## Quickstart & Local Verification

Run the complete test suite (52 tests covering safety invariants, canopy metrics, data validation, and vision adapter):
```bash
pytest tests/ -v
```
Or on Windows:
```powershell
.\run_all.ps1
```

## Running Colab Training (`vision/train_all.ipynb`)

Heavy GPU training is executed via `vision/train_all.ipynb` on Google Colab:
1. Open `vision/train_all.ipynb` in Google Colab with GPU runtime enabled (T4 GPU).
2. Mount Google Drive. Datasets are expected at either:
   - `/content/drive/MyDrive/BHOOYAM/PlantVillage.zip` and `/content/drive/MyDrive/BHOOYAM/tomato_dataset.zip`
   - Or existing folder `/content/drive/MyDrive/BHOOYAM/ml/hydro-ml/DATASETS/`
3. Execute the cells in sequential order:
   - **Cells 1–4**: Environment verification, dependency installation, Drive mount, and dataset staging.
   - **Cell 5**: Data preparation (`python data/prepare.py` - stratified 70/15/15 split, SHA-256 deduplication).
   - **Cell 6**: Exp 1 (Train Mendeley-7 on Mendeley train split).
   - **Cell 7**: Exp 2 (Domain Shift evaluation of PlantVillage model on Mendeley test split).
   - **Cell 8**: Exp 3 (Train Unified-12 model with balanced class weighting).
   - **Cell 9**: Temperature scaling calibration, robustness stress test, Grad-CAM saliency, and CPU latency.
   - **Cell 10**: Extract empirical priors to `config/priors.toml`, compile `results/MODEL_REPORT.md`, and run test suite.
   - **Cell 11**: Archive results into a timestamped zip on Google Drive.

## Honest Performance & Limitations

- **Domain Shift**: PlantVillage-trained models collapse when evaluated on Mendeley test images (accuracy drops from 97.41% to 22.97%), proving that models trained on homogeneous lab images key onto background artifacts rather than lesion morphology.
- **Defocus Vulnerability**: Gaussian blur reduces macro-F1 by 69.65%. Camera autofocus gating is mandatory.
- **Single Nutrient Class**: Only Magnesium Deficiency is visually represented; all other macronutrient deficiencies (N, P, K, Ca, Fe) depend on EC/pH sensor fusion in `diagnosis/nutrient_engine.py`.
- **Latency**: Single-core ONNX inference requires only 3.35 ms (p50) on CPU (~297 FPS), well within Pi edge hardware constraints.

## Run the random forest

```
pip install scikit-learn pandas matplotlib joblib numpy skl2onnx onnxruntime
cd decision && python train_decision.py
```
Outputs in `results/`: `decision_metrics.json`, `decision_results.png`, `decision_rf.joblib`, `decision_rf.onnx` (for the Rust daemon via `ort`).

## Run the vision model (Colab GPU, about 15 to 30 min)

1. Get a tomato image set organised as folders per class (PlantVillage tomato classes, for example `Tomato___Early_blight`, `Tomato___healthy`). **Check the dataset license before use.**
2. ```
   pip install torch torchvision scikit-learn matplotlib onnx onnxruntime
   cd vision && python train_vision.py --data /path/to/tomato --epochs 8 --out ../results/vision
   ```
3. Outputs: `vision_metrics.json`, `confusion_matrix.png`, `vision.onnx`, `vision_int8.onnx`, `class_names.json`.
4. PlantVillage has several photos of the same leaf, so the random split overestimates accuracy. For an honest number, also pass `--test-dir <other tomato folder with matching class names>` (for example a PlantDoc subset) and report that domain-shift accuracy next to the validation accuracy.
5. Not yet checked: that the script runs on your machine. If anything errors, paste the traceback to the agent.

## Showcase suggestion

1. Architecture and safety rules (the earlier deck).
2. Decision model: show `decision_results.png`, say clearly it is a simulator demo, and show the policy demo in `decision_metrics.json` (prediction, bounded target, dose in ml).
3. Vision model: show the training code, then your Colab run's confusion matrix and the domain-shift number.
4. Next steps: collect real logs and replace the simulator.
