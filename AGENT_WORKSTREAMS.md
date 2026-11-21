# Agent Workstreams: build order for the 6-day showcase

Put these files in the repo root before starting: `HYDROPONICS_SPEC.md`, `ELECTRONICS_PLAN.md`, this file. Run workstreams in order. Each ends with passing tests, an updated `docs/CHANGELOG.md`, and a short report of what is real, what is estimated, and what is still unverified.

**Rules for every workstream (same as before)**
- Safety limits in the spec (section 11) are never weakened. Pumps are driven only by the ESP32 control task.
- Use only files inside the project folder. Never invent numbers, classes, agronomic facts or sensor values.
- Every unknown constant goes in a config file labelled (TBD) or (assumption). Ask me instead of guessing.
- Everything must run in a **mock mode** (fake sensors, fake pumps, sample images) so development and the demo do not depend on live hardware.

## Showcase scope (what must work on day 6)

Input: a live camera frame or an uploaded image, plus current sensor readings.
Output on the website:
1. **Disease:** exact name, confidence, and cure steps for this plant.
2. **Nutrient deficiency likelihood:** a percentage for each likely nutrient, a severity estimate, and how far the solution strength is below the stage target. These are estimates, labelled as such.
3. **Environment check:** pH, TDS/EC, water and air temperature, humidity, light (PPFD, DLI), each with a status (ok / low / high).
4. **Recommended action:** direction and approximate size (raise or lower strength, pH up or down). Marked "approximate".
5. **Hardware proof:** pumps dispense a requested volume of plain water on command, safely, and the live camera feed works.

Not in this showcase: self-learning dosing (section 16 addendum). It stays on the roadmap slide.

## Workstream 1: ESP32 firmware (ESP-IDF, FreeRTOS)

```
Read ELECTRONICS_PLAN.md and HYDROPONICS_SPEC.md (sections 6, 7, 11). Build the ESP32 firmware in firmware/ with ESP-IDF in C.

Requirements:
- pins.h from the pin map in ELECTRONICS_PLAN.md section 4. Do not change pins without asking me.
- Drivers behind a thin hardware layer with a MOCK implementation: ADS1115 (pH on A0, TDS on A1, analog light on A2), BH1750, DS18B20, DHT22, float switch, pause button, TDS power switch (GPIO13), 4 dosing pump outputs (GPIO25, 26, 27, 33, active-high; the same signals drive either a MOSFET gate or a motor-driver IN1 pin) and the main pump relay output (GPIO32, open-drain active-low by default, polarity in config).
- Sensor task: median-and-mean filtering, pH two-point calibration, EC/TDS calibration with temperature compensation to 25 C, TDS scale from config (default 700), PPFD from lux with k per light source from config, running DLI. Calibration values stored in NVS. Never read pH while the TDS probe is powered.
- Control task: only task that drives pumps. Commands: dose(pump, ml) using calibrated ml_per_s, mix(seconds), pause, resume, stop. Rules: one dosing pump at a time, max run time per command, per-pump daily volume caps, float switch low stops all pumps, pause button stops all pumps, all pumps off at boot and on watchdog reset.
- Safety task with highest priority enforcing the rules and rejecting impossible readings (pH outside 0 to 14, TDS below 0, DS18B20 -127 or 85 C).
- UART2 (GPIO16 RX, GPIO17 TX, 115200 8N1), JSON lines with CRC32 exactly as in spec section 6: telemetry every 10 s, dose_event, fault, hb, ack. Commands from the Pi: cmd, targets.
- Serial console commands for calibration: cal_ph_a, cal_ph_b, cal_ec, cal_pump.
- Host-side unit tests for all pure logic (dose time calculation, filters, calibration maths, CRC, safety rules) that run without hardware.
Deliver: firmware/ project, docs/firmware_notes.md with wiring and calibration steps, tests. Stop after the host tests pass and report. Do not claim anything works on real hardware.
```

## Workstream 2: Raspberry Pi services

```
Build pi/ in Python (FastAPI later, so keep services importable). Read spec section 6 and ELECTRONICS_PLAN.md section 9.
- uart_bridge: read/write the ESP32 JSON lines with CRC check and reconnect; mock mode with a fake ESP32 that produces plausible telemetry.
- camera: capture a still every N minutes (config) and on demand, with a fixed resolution; provide an MJPEG live stream using picamera2, with USB webcam and sample-image fallbacks.
- storage: SQLite tables for telemetry, images (path and timestamp), diagnoses, dose events, faults. Pair each image with the nearest telemetry row by timestamp.
- Config in pi/config.toml (serial port, intervals, mock flags).
- Tests with the mock ESP32. Report what could not be tested without hardware.
```

## Workstream 3: Diagnosis engine

```
Build diagnosis/ combining the vision models and the sensor data. Inputs: image, sensor readings, growth stage, reservoir litres.

Disease:
- Use results/vision/vision.onnx (10 PlantVillage tomato classes). Output the top 3 with confidence. Temperature-scale the logits using the validation set so confidence is better calibrated; store the temperature in config.
- config/disease_care.toml: for each class, plain name, cause, hydroponic cure steps (remove infected leaves, airflow, lower humidity, avoid wetting foliage, sanitation), and a source URL from a university extension or similar. No pesticide brands or doses. Mark the file DRAFT: needs human review.
- If top confidence is below 0.6 or the image is not a leaf, say "uncertain, retake photo".

Deficiency likelihood (heuristic, label it as such everywhere):
1. Image evidence: p_img[i] from a deficiency classifier if results/deficiency/ exists. If it does not exist, fall back to colour-symptom features (yellow, purple, brown share of leaf pixels from vision/canopy.py style segmentation) mapped to a symptom list from config/deficiency_rules.toml. State which source is in use.
2. Sensor factors f_i from config/deficiency_factors.toml, all labelled (assumption), for example:
   pH above 6.5: Fe, Mn, P up. pH below 5.5: Ca, Mg, K up.
   TDS below the stage band: N, P, K, Ca, Mg up.
   TDS above the stage band: general deficiency down, salt stress up.
   Root-zone temperature below 18 C: P up. Humidity above 80 percent: Ca up.
3. Score: score_i = p_img[i] * f_i. Normalize over all classes including "none": P_i = score_i / sum(score_j). Output as a percentage.
4. Severity: affected_area_fraction from segmentation: mild below 10 percent, moderate 10 to 30 percent, severe above 30 percent (assumption, in config).
5. Solution strength gap, which is a real calculation: gap_pct = max(0, (target_tds - tds) / target_tds) * 100, using the stage target from config/baseline.toml.
6. Output example: "Magnesium likelihood 62 percent (estimated). Symptoms moderate, about 18 percent of leaf area. Solution strength 14 percent below the stage target."

Recommended action (approximate): from the TDS gap use dose formula ml_each = (target - tds) / stock_tds_per_ml * litres, capped by the step limit and the 2500 ppm ceiling. pH direction only if outside 5.5 to 6.5. If a nutrient cannot be dosed selectively with A and B, say a supplement is needed. If disease confidence is high, say inspect and treat the plant, nutrient dosing does not treat disease.

Return one JSON object with every field and its source (vision model, rule table, assumption, calculation). Add tests for the normalization, the safety caps and the "uncertain" cases. Never invent accuracy numbers.
```

## Workstream 4: Website

```
Build web/ with FastAPI and a simple frontend (plain HTML and JavaScript, no build step, all assets local so it works offline on the LAN). Pages:
- Live: MJPEG camera feed and a panel of current sensor readings with status colours.
- Analyze: upload an image, or press "use live frame". Show results as cards: Disease (name, confidence, cure steps), Deficiency likelihood (bars with percentages and a severity badge, labelled "estimated"), Environment (pH, TDS/EC, temperatures, humidity, PPFD, DLI), Recommended action (labelled "approximate").
- History: table and charts of telemetry and past diagnoses from SQLite.
- Pumps: manual test with an explicit confirm step, a "plain water test mode" toggle, and a visible stop button. No dosing from the website unless the ESP32 safety rules allow it.
- Settings (read-only): calibration values and configured limits.
Security: bind to the LAN, a simple access token, limit upload size and accept only image types, validate and re-encode uploads, never execute uploaded content.
Mock mode: the site must run on a laptop with sample images and fake telemetry.
Tests for the upload validation and the API responses.
```

## Workstream 5: Integration and demo

```
Create run_demo.sh (and run_demo.ps1) that starts the Pi services, diagnosis and website, in mock mode or real mode. Add a demo checklist in docs/DEMO.md: sample images (healthy, early blight, late blight, nutrient-deficient if available), scripted sensor scenarios (low TDS, high pH, high humidity), what to say, and a fallback plan if hardware or WiFi fails (recorded screen video, mock mode). Run an end-to-end test: image plus telemetry in, diagnosis out, shown on the website, and one plain-water pump command through the ESP32. Write docs/STATUS.md listing what is real, estimated, simulated and missing.
```

## Deficiency model data (do this in parallel, by hand)

- Search for a public tomato nutrient-deficiency image dataset and **check its license before use**. If you find one, train it with the same Colab notebook (`--name deficiency`), then tell the agent to switch the diagnosis engine from the fallback to the model.
- Collect your own images for the demo: one healthy leaf, and if possible leaves showing a clear symptom. Take them with the same camera and lighting as the live feed.

## Timeline

| Day | Focus |
|---|---|
| 1 to 2.5 | Electronics and firmware (ELECTRONICS_PLAN.md), Workstream 1 and 2 in parallel with wiring |
| 3 | Workstream 3 core (disease plus cure table, environment checks), deficiency data search and training |
| 4 | Workstream 3 (deficiency likelihood and action), start Workstream 4 |
| 5 | Workstream 4 and 5: website, integration, soak test |
| 6 | Final checks, rehearse the demo, present |

If you fall behind, cut in this order: history page, settings page, the deficiency classifier (keep the symptom-based fallback), the live pump from the website. Keep the disease plus cure, the environment readings, the percentages and the live feed.
