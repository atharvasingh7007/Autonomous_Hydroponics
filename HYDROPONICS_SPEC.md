# AI Hydroponics: Tomato Tower. Master Spec

Single source of truth for building this project. Read this file fully before writing any code. If this file and a request conflict, stop and ask the human.

Status: design complete, nothing built yet. Values marked **(draft)** are starting points to be tested, not verified facts. Values marked **(TBD)** are undecided: never guess them, put them in config and ask.

---

## 0. Rules for the agent

1. **Safety limits are sacred.** Never remove, weaken or bypass anything in section 11. Changing a limit needs explicit human approval in the chat.
2. **Hardware-independent first.** All control and ML logic must run and be tested on a laptop with simulated sensors and pumps. Put hardware behind a thin HAL/trait so mocks can replace it.
3. **No guessed constants.** Pins, reservoir volume, pump flow rates, probe calibration and stock concentration live in one config file each (`Kconfig`/header on ESP32, `config.toml` on the Pi). Anything unknown is TBD.
4. **Small, tested steps.** Each task ends with passing tests and a short note in `docs/CHANGELOG.md`. Do not start the next task with failing tests.
5. **The AI never drives pumps.** AI output is only bounded targets. Only the ESP32 control task commands pumps.
6. **No secrets in the repo.** Broker credentials and keys come from environment or a git-ignored file.
7. Prefer boring, well-known libraries. Pin versions.

---

## 1. Goal and scope

Automated tomato vertical-tower hydroponics. A camera and sensors feed models that decide nutrient strength (TDS/EC) and pH targets per growth stage. A safe closed-loop controller doses in small steps, re-measures and repeats.

- **Main focus:** deciding nutrient and pH dosing per growth stage from images plus sensor readings.
- **Secondary:** disease detection, deficiency detection, harvest-readiness (ripeness).
- **First iteration:** models trained only on public datasets plus the rule-based baseline. Learned dosing starts only after own logged data exists.
- **Crop:** tomato, variety (TBD), vertical tower, plant sites (TBD).

Non-goals for now: multiple crops, mobile app, automatic water top-up, automatic solution replacement.

---

## 2. Hardware

| Item | Detail |
|---|---|
| Microcontroller | ESP32, firmware in C on ESP-IDF with FreeRTOS |
| Computer | Raspberry Pi Zero 2 W (512 MB RAM, built-in 2.4 GHz WiFi), Pi camera (22-pin connector) |
| Sensors | pH, TDS/EC, water temperature, air temperature, humidity, light, float switch (low level) |
| Pumps | 4 peristaltic: A, B, pH down, pH up. 1 main circulation pump (also mixes) |
| Power | Separate 12 V supply for pumps with flyback diodes. Clean 5 V 2.5 A+ for the Pi. Isolated or filtered supply for the pH probe |
| Nutrients | GreenLoop Tomato & Veggies, stocks A and B |
| Link | UART between ESP32 and Pi. Pi uses its own WiFi for the cloud |

Pins and driver channels: **(TBD)**. Define all pins in one header, `firmware/main/pins.h`.

---

## 3. Architecture

```
 sensors ─┐                              ┌─ camera
          ▼                              ▼
   ┌────────────┐   UART JSON lines   ┌──────────────────┐   MQTT + HTTPS   ┌────────┐
   │   ESP32    │◄───────────────────►│  Pi Zero 2 W     │◄────────────────►│ Cloud  │
   │ FreeRTOS   │  telemetry ──►      │  Rust daemon     │  readings, cmds  │ store, │
   │ control +  │  ◄── targets, cmds  │  SQLite log      │  images (HTTPS)  │ train, │
   │ safety     │                     │  ONNX inference  │                  │ dash   │
   └─────┬──────┘                     └──────────────────┘                  └────────┘
         ▼
   4 dosing pumps + main pump
```

Responsibilities:

- **ESP32:** read sensors, run the dosing state machine, enforce all hard limits, drive pumps. Works fully without the Pi or cloud, using stored baseline targets.
- **Pi:** capture images, pair them with telemetry by timestamp, run vision and decision models, send targets, buffer data locally, sync to cloud.
- **Cloud:** storage, training (Python on PC or GPU), dashboard, alerts. Not in the control path.
- **Data flow:** telemetry and images share timestamps. Models output targets. ESP32 turns targets into small dose steps and re-measures.

---

## 4. Repository layout

```
/
├─ HYDROPONICS_SPEC.md        this file
├─ docs/                      CHANGELOG.md, wiring.md, calibration.md
├─ protocol/                  uart.schema.json, test vectors (shared by firmware and Pi)
├─ firmware/                  ESP-IDF project (C, FreeRTOS)
│  ├─ main/                   tasks, pins.h, config
│  ├─ components/control/     pure C dosing logic, no hardware calls, unit tested on host
│  └─ components/hal/         sensors, pumps, uart (mockable)
├─ pi-daemon/                 Rust (tokio, serialport, rusqlite, rumqttc, reqwest, ort)
├─ ml/                        Python: data, training, evaluation, export
│  ├─ vision/
│  ├─ decision/
│  └─ export/                 ONNX/TFLite artifacts + model cards
├─ sim/                       reservoir simulator + replay tools
└─ config/                    baseline.toml (stage table), pi.toml.example
```

---

## 5. Nutrient and agronomy baseline

Source: GreenLoop usage sheet and guide supplied by the user. Treat the sheet as authoritative for product handling.

**Stock preparation:** dissolve each bottle (A and B) separately in 1 litre of RO water. Stocks keep for months in shade.

**Feeding solution:** water first, add stock A, mix, then add stock B. Never mix concentrated A and B.

| Strength | Stock per litre of water (each of A and B) | TDS added (guide) |
|---|---|---|
| Half (normally sufficient for all stages) | 5 ml | about 505 ppm |
| Full | 10 ml | about 1010 ppm |

- The guide says 1 ml of each stock per litre adds about **101 TDS** for Tomato & Veggies. Total TDS = water TDS + added TDS. **Measure this with the real meter once** and store it as `stock_tds_per_ml` in config.
- Replace the whole solution when TDS builds up to about 2500 ppm, or after roughly 10 to 14 weeks.
- pH ideal 5.5 to 6.5. Above 6.5 calcium precipitates. Plant roots tend to raise pH; the nutrients lower it. Expect **pH down to be used most**; pH up rarely.
- Solution temperature 25 °C or below (30 °C max). Keep it dark and oxygenated. Use soft or RO water (TDS under 100 preferred).
- Allow about 3 to 4 litres of solution per plant.
- The guide's crop table lists tomato EC 2.0 to 5.0 mS/cm. This is very wide and inconsistent with the guide's own dosing. **Do not use it as a target.** Use the stage table below.
- TDS scale: the guide's tables use 700 ppm per 1 mS/cm. Always log raw EC and the converted TDS.

### Stage baseline table (draft)

Defined in `config/baseline.toml`. Targets are total TDS ppm, including water TDS.

| Stage | Approx. timing | Added TDS target | pH target |
|---|---|---|---|
| seedling | weeks 0 to 3 | about 500 (5 ml/L each) | 6.0 |
| vegetative | week 3 to first flowers | about 500 to 1000 | 6.0 |
| flowering_fruiting | first flowers to harvest | about 1000 (10 ml/L each), ceiling 2500 | 6.0 |

- Stage boundaries are measured by day count and by the vision model, with a human override.
- The A:B ratio stays **1:1**. The AI does not shift the ratio in the first versions.

### Dose math

```
ml_of_each_stock = (target_tds - current_tds) / stock_tds_per_ml * reservoir_litres
```

- Dose A and B in equal volumes, clamped by the step limits in section 11.
- If current TDS is above target, do not dose. Raise an `OVER_TARGET` notice. Dilution with plain water is manual.
- Example: 25 L reservoir, +200 ppm needed, 101 ppm per ml, about 50 ml of each stock.
- Treat the result as an estimate. Always re-measure after mixing.

### Harvest readiness

Define by ripeness stage (green, breaker, turning, pink, light red, red) and days after flowering. The vision model outputs ripeness. Recommend harvest at breaker through light red. Alert when fruit reaches red to avoid overripe fruit.

---

## 6. UART protocol

- 115200 baud, 8N1, UTF-8, **one JSON object per line** (`\n` terminated), max 512 bytes.
- Every message has `v` (1), `type`, `seq` (uint32, per sender), `t` (unix ms, from the Pi's clock when known, otherwise ESP32 uptime ms with `"clock":"uptime"`).
- Every message ends with `crc`: CRC32 (hex, 8 chars) over the JSON text without the `crc` field. Messages with bad CRC are dropped and counted.
- Schema and test vectors live in `protocol/`. Firmware and Pi must pass the same vectors.

### ESP32 to Pi

```json
{"v":1,"type":"telemetry","seq":101,"t":1730000000000,"ph":6.02,"ec_ms_cm":1.21,"tds_ppm":847,"water_c":23.4,"air_c":27.1,"rh":61.0,"lux":18500,"level_ok":true,"state":"idle","mode":"auto","crc":"A1B2C3D4"}
{"v":1,"type":"dose_event","seq":102,"t":1730000010000,"pump":"A","ml":12.5,"reason":"tds_gap","tds_before":820,"ph_before":6.02,"crc":"..."}
{"v":1,"type":"fault","seq":103,"t":1730000020000,"code":"SENSOR_PH_RANGE","severity":"warn","detail":"ph=14.2","crc":"..."}
{"v":1,"type":"hb","seq":104,"t":1730000030000,"uptime_s":86400,"mode":"auto","crc":"..."}
```

- `telemetry` every 10 s (config). `pump` is one of `A`, `B`, `PH_DOWN`, `PH_UP`, `MAIN`. `mode` is `auto`, `manual` or `safe`. `severity` is `info`, `warn` or `critical`.

### Pi to ESP32

```json
{"v":1,"type":"targets","seq":55,"t":1730000000000,"tds_ppm":1000,"ph":6.0,"valid_for_s":3600,"source":"baseline","stage":"vegetative","crc":"..."}
{"v":1,"type":"cmd","seq":56,"t":1730000000000,"action":"pause","args":{},"crc":"..."}
{"v":1,"type":"hb","seq":57,"t":1730000030000,"crc":"..."}
```

- `source` is `baseline`, `ai` or `manual`. `action` is one of `pause`, `resume`, `dose_now`, `calibrate_ph`, `flush`, `set_mode`.
- ESP32 replies to `targets` and `cmd` with `{"type":"ack","ref_seq":55,"ok":true,"err":null}`.

### Timeout rules (ESP32 side)

- Targets are only used until `valid_for_s` expires. After that, fall back to the stored baseline for the current stage (kept in NVS).
- No Pi heartbeat for 120 s (config): keep running on baseline targets and set `pi_link=false` in telemetry. Do not stop dosing.
- The ESP32 **clamps incoming targets** to the hard bounds in section 11. Out-of-bounds targets are rejected with an `ack` error, not applied.

---

## 7. ESP32 firmware spec (ESP-IDF + FreeRTOS)

### Tasks

| Task | Priority | Job |
|---|---|---|
| safety | highest | checks limits, sensor sanity, dry-run, watchdog. Can force all pumps off at any moment |
| control | high | dosing state machine. **Only task allowed to command pumps** |
| sensor | medium | samples all sensors on a fixed period, filters, publishes to a queue |
| uart_comms | medium | parses and sends messages, tracks heartbeat, CRC, acks |
| housekeeping | low | status LED, NVS writes, optional local log |

Rules: tasks communicate through queues and event groups, not shared globals. Use the task watchdog. Boot into a safe state: all pumps off, mode `safe` until sensors are valid.

### Control state machine

```
IDLE → MEASURE → PLAN → DOSE_A → MIX_A → REMEASURE_A → DOSE_B → MIX_B → REMEASURE_B
     → PH_ADJUST → SETTLE → IDLE
any state → FAULT / SAFE on safety event
```

- Run MEASURE every N minutes (config, start 15). Dose only if the error exceeds a deadband.
- **MIX:** main pump runs for `mix_min` (start 3, draft). **SETTLE:** wait `settle_min` (start 2, draft) before reading pH or TDS, so pump noise has died down.
- pH: use a deadband of ±0.2 around target. Dose `PH_DOWN` or `PH_UP`, never both in one cycle. Wait `min_ph_wait_min` (start 10, draft) between pH doses.
- After a full cycle, require the measurement to move in the expected direction. If it does not, raise `DOSE_NO_EFFECT` and stop dosing that pump.

### Calibration (stored in NVS)

- Pump flow in ml/s per pump, measured by running the pump into a measuring cylinder, repeated 3+ times.
- pH two- or three-point calibration. TDS/EC with a known standard solution plus temperature compensation.
- A `calibrate_*` command or button starts the routine. Never dose without valid calibration.

### Pure logic

All dose maths and state transitions go in `components/control/` as pure C functions taking inputs and returning actions. No hardware calls. Unit test on the host.

---

## 8. Pi daemon spec (Rust)

Modules:

| Module | Job |
|---|---|
| `uart` | read/write JSON lines, CRC check, reconnect |
| `db` | SQLite (`rusqlite`): telemetry, doses, images, decisions, faults |
| `camera` | call `rpicam-still` on a schedule (every 15 to 60 min, config), store file path + timestamp |
| `pair` | match each image to the nearest telemetry row |
| `vision` | run the vision model via `ort` (ONNX Runtime) |
| `policy` | rule engine + decision model, **clamps output to hard bounds**, falls back to baseline |
| `mqtt` | `rumqttc`, QoS 1, TLS, reconnect |
| `uploader` | HTTPS upload of images, resumable, uses the same id as telemetry |
| `config` | `config.toml` parsing |
| `scheduler` | periodic jobs |

Rules:

- Buffer everything locally in SQLite and sync when online. WiFi outages must never affect dosing.
- The Pi sends **targets**, never raw pump runtimes.
- If vision confidence is below a threshold (config, start 0.6) or a sensor looks wrong, send baseline targets with `source:"baseline"`.
- Log every decision with its inputs, model version and output, so it can be replayed.
- Keep RAM low (512 MB total). Capture an image every few minutes at most. Do not train on the Pi.

---

## 9. ML spec

### Principle

Train in Python on a PC or GPU. Export to ONNX (or int8 TFLite). Run on the Pi from Rust. Images show how the plant responds. Sensors show what is in the water. Both are needed, and a camera alone cannot see concentration.

### Datasets (first iteration: public only)

- PlantVillage (tomato leaf diseases), PlantDoc, and public Kaggle tomato deficiency and ripeness datasets. **Verify each license, class list and capture conditions before use.** Record them in `ml/DATASETS.md`.
- Public deficiency data is limited and lab-style. Expect a domain gap. Plan to add own images later.
- Public data cannot train the dosing decision. Dosing logic in the first version is the rule engine on the stage baseline.
- Wageningen Autonomous Greenhouse Challenge data may help study climate and crop logs. Check which crop each edition used.

### Vision model

- Backbone: MobileNetV3 or EfficientNet-Lite, transfer learning (freeze, train head, then fine-tune top layers). Input about 224×224.
- Outputs: growth stage (seedling, vegetative, flowering, fruiting), deficiency (multi-label, e.g. N, P, K, Ca, Mg, Fe, none), disease (PlantVillage tomato classes plus healthy), ripeness (green, breaker, turning, pink, light red, red), confidence.
- Canopy area and growth rate: classic image processing (green-pixel segmentation), not deep learning.
- Split by plant and by date. **Never random-split frames of the same plant.**
- Export int8 ONNX/TFLite. Measure latency and RAM on a real Pi Zero 2 W.
- Ship each model with a model card: data, metrics, confusion matrix, known failure modes.

### Decision model

1. **Rule engine (day one):** stage baseline table plus simple rules (for example, deficiency flag plus pH drift, or faster-than-normal TDS drop, nudges targets a small step within bounds).
2. **ML model (after real logs):** random forest first (good on small tabular data, feature importances, cannot extrapolate beyond training data, which is a safety benefit). Compare with XGBoost or LightGBM and keep the better one on held-out grow cycles. Export to ONNX.
3. Offline RL or bandits only with lots of data. Not now.

Features: vision outputs, TDS and pH levels and slopes over 6/24/72 h, TDS and water consumption rate, water and air temperature, humidity, light, days since transplant, recent dose history.

Outputs: target TDS adjustment and target pH adjustment, **bounded** (for example ±0.3 mS/cm around baseline, within section 11 limits).

Labels: outcomes over the next 3 to 7 days (growth rate, health score, deficiency flags). There is no ground truth for the ideal EC, only outcomes.

### Evaluation

- Vision: per-class precision and recall, held-out plants and dates, on-device speed.
- Decision: in shadow mode, compare against the baseline over full grow cycles. It must never leave the safe bounds in any replay.

---

## 10. Cloud

- MQTT broker (managed or Mosquitto). Topics: `hydro/<device>/telemetry`, `hydro/<device>/dose`, `hydro/<device>/fault`, `hydro/<device>/cmd`. QoS 1, TLS, per-device credentials.
- Images over HTTPS to object storage, keyed by the same id as telemetry.
- Dashboard for readings, images, decisions, faults, and a pause or kill control.
- Training pipelines run off the cloud store.

---

## 11. Safety invariants (never violate)

These are enforced on the **ESP32 itself**, independent of the Pi.

| Rule | Limit |
|---|---|
| A and B never meet concentrated | Dose A, circulate (mix), then B, circulate |
| pH window | Targets only within 5.5 to 6.5. Deadband ±0.2 |
| TDS ceiling | Target never above 2500 ppm without human approval |
| Dose step | Max about 100 ppm change per step (draft), then mix, settle, re-measure |
| Daily caps | Per-pump daily maximum volume (config), stop and alert when reached |
| Minimum wait | Between doses of the same pump (config) |
| Dry run | Float switch low stops all pumps, including the main pump |
| Sensor sanity | Reject impossible values (pH outside 0 to 14, TDS negative, stuck values). On failure, stop dosing and raise a fault |
| No-effect check | If a dose does not move the measurement, stop that pump and raise `DOSE_NO_EFFECT` |
| Fail-safe boot | All pumps off at boot and on watchdog reset |
| AI authority | Targets only, inside bounds. Low confidence, bad input, or link loss falls back to baseline |
| Manual stop | Hardware button and `pause` command stop dosing immediately |

Operating rules: soft or RO water, solution at 25 °C or below, calibrate pH regularly (weekly), calibrate pumps before first use, test on plain water before nutrients.

---

## 12. Phases and acceptance criteria

Timelines are rough estimates. A tomato cycle takes about 3 to 4 months.

| Phase | Output | Done when |
|---|---|---|
| 0 Baseline and scope | `baseline.toml`, metric definitions, experiment plan | Table reviewed by the human |
| 1 Sensors and logging | ESP32 reads all sensors, Pi logs telemetry and images with timestamps, calibration docs | 72 h continuous logging with plausible stable readings |
| 2 Vision model | Trained, exported, evaluated model + model card | Acceptable held-out accuracy, runs on the Pi within a few seconds per image |
| 3 Dosing controller | ESP-IDF control loop with all limits, pump calibration | Holds TDS and pH on a real reservoir for several days, no limit breached |
| 4 Pi and cloud | UART protocol, Rust daemon, MQTT, uploads, dashboard | A week unattended, dosing unaffected by forced WiFi outages |
| 5 Shadow mode | AI suggests, baseline controls | Safe in every case, plausible gain over baseline across a grow cycle |
| 6 AI target control | Staged autonomy: human approval, narrow band, wider band | A full grow cycle with no safety incident |

Experiment design: two towers or pot groups with different strength setpoints (for example half and full strength) so outcomes can be compared. Optional side plants grown on deliberately wrong conditions to create labelled deficiency images.

Metrics: TDS and pH error, growth rate (canopy area per day), health score 1 to 5, deficiency incidents, ripeness at harvest, yield.

---

## 13. Testing and simulation

- **Control logic:** host unit tests with fixed inputs and expected actions. Include every safety rule as a test.
- **Protocol:** shared test vectors in `protocol/` for valid, malformed, bad-CRC and oversize messages.
- **Simulator (`sim/`):** reservoir model: given volume, stock concentration (`stock_tds_per_ml`), pump flow and mixing delay, predict TDS and pH after a dose. Validate against real dose logs later.
- **Replay:** feed logged data through the rule engine and ML model and compare targets.
- **Failure injection:** missing sensor, stuck probe, noisy readings, low vision confidence, absurd model output, UART silence, WiFi loss, brown-out reset.
- **Hardware-in-loop:** plain water first, then nutrients.

---

## 14. Open decisions (TBD)

- Tomato variety and number of plant sites (sets reservoir size at 3 to 4 L per plant)
- Reservoir working volume (config value, measure at each refill)
- Pin map, driver boards, pump models and flow rates
- Water source TDS and measured TDS per ml of the real stock mix
- Which public datasets pass the license and quality check
- Broker and storage provider
- Camera mounting and lighting
- Second-tower strength setpoints

---

## 15. Task order for the agent

Do these in order. Each task must finish with passing tests, then wait for human review if marked **[review]**.

1. **Scaffold:** repo layout, CI-style test scripts, `docs/CHANGELOG.md`, config examples. **[review]**
2. **Protocol:** `protocol/uart.schema.json` and test vectors, with a CRC32 reference implementation in C and Rust.
3. **Control library:** `components/control/` pure C: dose math, state machine, all section 11 limits, host unit tests.
4. **Simulator:** `sim/` reservoir model and a closed-loop test that runs the control library against it. **[review]**
5. **Firmware:** ESP-IDF tasks (safety, control, sensor, uart_comms), HAL with mocks, `pins.h` left as TBD placeholders.
6. **Pi daemon:** UART, SQLite, camera, pairing, policy with baseline only, MQTT and uploader with local buffering.
7. **ML data and vision:** dataset notes, preprocessing, training script, evaluation with plant/date splits, ONNX export, model card. **[review]**
8. **Inference in the daemon:** load the model via `ort`, confidence fallback, decision logging.
9. **Decision model:** rule engine first, then tabular model pipeline ready for real logs.
10. **Integration:** hardware-in-loop on plain water, then shadow mode tooling. **[review]**

If anything is unclear, ask. Never fill in an unknown constant with a guess.
