## 16. Autonomous Experience Loop (act, observe, learn)

Addendum to HYDROPONICS_SPEC.md. Append as section 16. It extends sections 5, 9 and 11 and never overrides them. If anything here conflicts with section 11 (safety invariants), section 11 wins.

### 16.1 What "learning" means here

The system does not learn "everything automatically". It improves four specific things, each with its own method and speed:

| What is learned | Method | Speed | Data source |
|---|---|---|---|
| A. Reservoir response: real TDS per ml of stock, mixing delay, pH change per ml of pH-down | System identification: compare TDS/pH before and after each dose and update bounded estimates | Fast (days) | Dose events plus telemetry |
| B. Uptake and pH drift per day | Random forest, retrained on the accumulated log. Daily data, refit between steps | Medium (weeks) | Telemetry plus canopy metrics |
| C. Best strength inside the allowed band, per growth stage | Small contextual bandit over a few discrete strength levels | Slow (grow cycles) | Decision log with outcome scores |
| D. Vision (disease and deficiency) | Active learning: low-confidence images go to a labelling queue, retrain offline | Slow (needs human labels) | Images plus human labels |

Honest limit: plants respond over days, and a stage lasts 3 to 7 weeks. One tower gives only a few dozen decisions per stage. Learning C will be slow and noisy, and cannot be trusted without a control tower or multiple cycles. A and B are the realistic early wins.

### 16.2 The loop

1. **Observe (t0):** image plus sensors give the diagnosis (disease, deficiency with confidence) and features.
2. **Decide:** the policy proposes an action: strength change, dilution, pH correction, or "alert human". Lockout check first (pH window), then disease override, then strength change (see section 5 and the adjust module).
3. **Act:** the Pi sends bounded targets. The ESP32 doses in small capped steps, mixes, settles, re-measures (section 7).
4. **Cool-down:** no further change of the same kind for 24 to 48 hours (config).
5. **Re-observe (t1):** new image plus sensors, same camera position and lighting.
6. **Evaluate:** compute the outcome score (16.4).
7. **Log:** store state, action, outcome, stage, model versions (16.3).
8. **Learn:** update A immediately (bounded), B and C on a schedule, D offline.
9. **Adapt:** apply the new learned values only inside the allowed bands, with a version number.

### 16.3 Decision log schema (SQLite on the Pi, mirrored to cloud)

One row per decision, with these fields:
`decision_id, t0, t1, stage, day, features_t0 (JSON), diagnosis_t0 (JSON: disease, deficiency, probabilities), action_type, action_params (JSON: ml_A, ml_B, water_l, ph_dir), executed (bool), exec_result (JSON: tds_before/after, ph_before/after), outcome_features_t1 (JSON), outcome_score, outcome_valid (bool), model_versions (JSON), policy_source (rule / ml / manual), operator_override (bool), notes`.

Rules: never delete rows. Mark rows invalid (outcome_valid = false) if a confounder occurred (power loss, manual intervention, solution replaced, light failure).

### 16.4 Outcome score (draft, weights are assumptions to be tuned)

Score between -1 and +1, computed from t0 to t1:
- Symptom change: deficiency or yellowing getting better or worse (image model plus yellow_share), weight 0.35
- Growth: canopy growth rate vs the stage's expected rate from the log, weight 0.30
- Stability: TDS and pH kept inside their bands, no limit events, weight 0.20
- Harm penalties: new burn signs, TDS above the stage band, new disease signs, weight 0.15 (subtracted)

Every weight lives in config and is labelled (assumption). Report the score with its components, never as a single opaque number. Scores are noisy. Require repeated evidence (16.5 C) before anything is learned from them.

### 16.5 Learning components

**A. System identification (start here).** Estimate `stock_tds_per_ml` (initial value from the guide, about 101), mixing delay, and pH change per ml of pH-down from the before/after readings of each dose. Use a bounded running estimate (for example a weighted average or recursive least squares) and clamp it to plus or minus 30 percent of the configured value. If the estimate leaves that range, raise a `CALIBRATION_SUSPECT` fault and stop learning. This also yields the pH-down calibration needed to fill the TBD amount in section 5.

**B. Uptake and drift model.** The random forest from section 9, retrained between steps on the growing log. Compare each retrain against the previous version on held-out grow cycles or time blocks. Promote only if it is better. Keep the previous version for rollback.

**C. Strength bandit per stage.**
- Arms: a small set of strength levels inside the stage's allowed band (config, for example 3 to 5 levels, never outside the band or the ceiling).
- Method: Thompson sampling or UCB on the outcome score. Minimum samples per arm before any preference is acted on (config, default 5).
- Explore only when the plant is healthy and no disease or deficiency flag is active. No exploration while a problem is being treated.
- One change at a time. Do not change strength and pH targets in the same window, so effects can be attributed.
- Evidence requirement: preferred arm must beat the baseline arm by a margin with a stated uncertainty, ideally confirmed on a control tower.
- Reset or re-weight the bandit when the stage changes.

**D. Vision active learning.** Images with confidence below the threshold, or where vision and sensors disagree, go to a labelling queue. A human labels them. Retrain offline in Colab or on a PC, evaluate on held-out data, and only then replace the ONNX model. Never retrain on the Pi.

### 16.6 Autonomy levels

| Level | Behaviour | Promote when |
|---|---|---|
| L0 Observe | Logs and diagnoses only, baseline controls | Sensors and logging stable for a week |
| L1 Suggest | Proposes actions, human approves in the dashboard | Proposals judged safe and sensible for at least one full stage |
| L2 Narrow auto | Executes strength and pH changes inside a narrow band around baseline | No safety events and outcome scores not worse than baseline over a full stage |
| L3 Wider auto | Wider band | Evidence from a control tower or several cycles |

Demote automatically to L1 on any critical fault, two consecutive worsening outcomes, `CALIBRATION_SUSPECT`, or sensor disagreement.

### 16.7 Guardrails for automatic action

- All limits in section 11 stay enforced on the ESP32. Learned values never change firmware limits, band edges or the 2500 ppm ceiling.
- One variable changed at a time. Maximum one strength change per 24 hours. Per-day total dose caps.
- Rollback: if the outcome worsens on two consecutive evaluations, return to the baseline target and drop to L1.
- Disease override: if disease confidence is high, no nutrient change. Alert and show the cure steps.
- Cannot-do actions (selective Ca, Mg, Fe dosing, with the current A and B hardware only): never improvise. Alert the human and log it.
- Every learned parameter is versioned, bounded, and logged with the data that produced it.
- Dashboard kill switch and a hardware stop button always work.
- Any change to safety limits or firmware needs explicit human approval.

### 16.8 Evidence and confounding

- Run a control: a second tower (or pot group) on baseline settings, so outcomes can be compared. Without a control, outcome scores mix the effect of the action with light, temperature and plant age.
- Log light, temperature, humidity and any manual interventions with every decision.
- Report uncertainty with every learned preference. If there is not enough data, say "not enough evidence" and keep the baseline.

### 16.9 Build order (simulation first, hardware later)

1. Decision log schema and storage, with tests.
2. Outcome score module with unit tests on hand-made before/after examples.
3. Closed-loop simulator (extend `sim/`): reservoir response, a simple simulated plant response to strength, noise, and the 24 to 48 hour cool-down. Everything it produces is labelled SYNTHETIC.
4. Learning component A (system identification) tested in the simulator with a known true `stock_tds_per_ml`: it must converge and stay inside its clamp, and it must raise `CALIBRATION_SUSPECT` when fed bad data.
5. Learning component C (bandit) tested in the simulator against a known best arm. Show how many decisions it needs, and that it never leaves the safe band.
6. Autonomy levels and demotion logic with tests, including rollback after two bad outcomes.
7. Integration with the Pi daemon and ESP32 only after the above pass.

Acceptance: in simulation, the loop acts, waits, re-measures, scores, logs and learns, never violates a section 11 limit, rolls back when outcomes worsen, and every number in the demo report comes from a log file.
