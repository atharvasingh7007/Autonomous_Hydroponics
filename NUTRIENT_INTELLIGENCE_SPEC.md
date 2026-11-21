# Nutrient Intelligence Spec: diagnose, dose, wait, re-check, adjust

Main source for the diagnosis and dosing-feedback software. Works with HYDROPONICS_SPEC.md (section 11 safety limits always win) and SPEC_ADDENDUM_LEARNING_LOOP.md. A working prototype of the core logic is in `nutrient-engine/` (11 passing tests). Everything marked **(assumption)** is a draft number to be reviewed and tuned.

## 1. Goal and honesty rules

Given a leaf image and sensor data, estimate **which nutrient problem is likely, with a percentage, and how much**, then apply a bounded correction, wait, re-check, and adjust.

- Percentages are **estimates from an assumption-based rule model**, not measurements. Label them that way on screen.
- Only **magnesium** has a trained image model (public data). N, P, K, Ca and Fe come from colour-symptom rules plus sensor evidence.
- "By how much" has two parts: a **real measured number** (how far the solution strength is below the stage target) and a **symptom severity estimate** (affected leaf area). The system never claims it measured a single nutrient's concentration.
- Many yellowing symptoms are caused by pH, strength or root-zone problems, not missing nutrient. The engine always includes those as competing explanations and **fixes confounders first**.

## 2. Architecture (layers)

1. **Perception:** image quality gate; disease CNN (PlantVillage, 10 classes); Mg/health CNN (Mendeley set); colour-symptom feature extractor.
2. **Evidence:** sensor values and trends (pH, TDS, water and air temperature, humidity, light), growth stage, leaf position, case history.
3. **Inference:** Bayesian-style scoring over 9 hypotheses (healthy, N, P, K, Mg, Ca, Fe, other_stress, other_nutrient) using the knowledge base. Output: percentages, confidence, reasons.
4. **Planner:** ordered rules turn the diagnosis into bounded actions (section 6).
5. **Execution:** the Pi sends targets to the ESP32. Hard limits stay on the ESP32. In mock mode, actions are only logged.
6. **Case manager:** keeps a case open, schedules re-checks, classifies the outcome, decides the next step (section 7).
7. **Presentation:** the website shows probabilities, reasons, severity, the action and the case timeline.

## 3. Evidence and features

**Leaf position** (old/lower, new/upper, all, unknown) matters a lot: N, P, K, Mg show first on old leaves, Ca and Fe on new ones. A single-leaf photo cannot show it, so the upload form has a **"which leaves are affected" selector**. A whole-plant live frame can estimate it later.

**Colour-symptom features** from a segmentation script (each 0 to 1, assumption on thresholds):
- `uniform_yellow`: share of leaf pixels that are yellow-green with low contrast between vein and blade
- `interveinal`: yellow between green veins (yellow pixels away from a vein mask, for example from a ridge filter)
- `marginal_scorch`: yellow or brown pixels along the leaf edge
- `purple`: purple or reddish pixels
- `affected_fraction`: share of leaf area that is symptomatic

**Image-model evidence:** the Mg model's calibrated probability enters as a likelihood ratio (its odds divided by its training-set odds, clipped), applied to Mg only. The interveinal feature is down-weighted by half when the Mg model is present, to avoid counting the same evidence twice. The disease model sets a "disease first" flag above 0.6 confidence.

**Quality gate:** reject blurry, dark or no-leaf images and ask for a retake. Record `image_ok` for the case manager.

## 4. Inference equations

For hypothesis h:

`score_h = log prior_h + sum over symptoms w_s * log( x_s * P(s|h) + (1 - x_s) * (1 - P(s|h)) ) + log P(position|h) + log LR_image(h) + sum over fired sensor rules log factor_h`

- `x_s` is the symptom strength (soft evidence). `w_s` is 1, or 0.5 for the interveinal feature when the Mg model is present.
- Healthy also gets a factor that falls as `affected_fraction` rises above 0.05.
- **Sensor rules** (multipliers, assumption): pH below 5.5 raises Mg, Ca, K, P and other_stress; pH above 6.5 raises Fe, P, Ca and other; pH inside the window lowers other_stress; strength more than 20 percent below the stage target raises N, K, P, Mg, Ca; more than 40 percent above raises other_stress; water above 27 C raises other_stress; below 18 C raises P; humidity above 80 percent raises Ca.
- **Posterior:** `p_h = softmax(score / T)` with temperature T = 1.5 (softens overconfidence), and the displayed maximum is capped at 90 percent.
- **Confidence:** high if top at least 70 percent with a margin of 30 points, medium if top at least 45 percent, otherwise low.
- **Reasons:** the three evidence items that favour the top hypothesis over the runner-up.
- Full tables are in `nutrient-engine/knowledge_base.toml`. Review them with a plant expert. Tune them with real cases. Later, fit the weights from logged outcomes.

## 5. Severity and "by how much"

- **Severity tier** from `affected_fraction`: mild up to 10 percent, moderate 10 to 30, severe above 30 (assumption). **Index** = min(100, 200 x fraction).
- **Strength gap (real)**: `gap_pct = (stage target - measured TDS) / stage target x 100`.
- Report both: for example "Magnesium estimated 59 percent, symptoms moderate (about 20 percent of leaf area), solution strength 1 percent below target".

## 6. Planner and dose math (ordered, first match wins where noted)

1. **Disease first:** if the disease model is confident, output "inspect and treat", no nutrient change.
2. **Confounders:** pH outside 5.5 to 6.5 gives a pH correction (direction now, amount only after the pH-down calibration exists) and holds nutrient changes. Water above 28 C gives a warning. TDS more than 40 percent above target gives a dilution volume: `water_l = litres x (TDS - target) / target`.
3. **Measured low strength** (more than 10 percent below the stage target, no hold): raise strength toward the target. This is a measured fact, independent of the diagnosis.
4. **Symptom-driven step** (strength fine, top hypothesis is N, P, K, Mg, Ca or Fe with at least 35 percent, moderate or severe symptoms with at least 50 percent): small bump (50, 100 or 150 ppm by tier, scaled by probability).
5. **All raises:** capped at 100 ppm per step, stage maximum and the 2500 ppm ceiling. `ml_each_stock = delta_ppm / stock_tds_per_ml x litres`, equal A and B (A:B stays 1:1).
6. **Nutrients A and B cannot target** (Mg, Ca, Fe): output "supplement needed" with the note, as a manual action.
7. Otherwise: monitor and retake the photo in 24 hours.

## 7. Case loop: act, wait, check, adjust

Case states: OPEN, PRECHECK, INTERVENE, WAIT, REEVALUATE, then RESOLVED, ESCALATE, ROLLBACK or NEEDS_HUMAN.

**Two check windows (important):**
- **48 to 72 hours: chemistry check.** Did TDS and pH reach their targets? Did the symptom area stop spreading? Existing yellow leaves rarely turn green again, so judge **progression**, not recovery.
- **5 to 7 days: new-growth check.** Plants show correction in new leaves. Judge new growth colour and the symptom area on new leaves. Two to three days alone cannot confirm plant recovery.

**Outcome classification** (before vs after, same camera position or tagged leaf): `inconclusive` (bad image), `chemistry_not_achieved` (TDS beyond 10 percent of target or pH outside the window), `worsening` (affected area up 5 points or more), `improving` (down 3 points or more), otherwise `stable`.

**Next step:**

| Outcome | Next step |
|---|---|
| inconclusive | Retake the photo |
| chemistry_not_achieved | Re-dose within the same caps |
| worsening | Roll back to the baseline target, alert a human |
| improving | Hold and re-check. After two improving checks, mark resolved |
| stable before the plant window | Wait for new growth |
| stable after the plant window | Escalate one step (at most 2 escalations), then try the next hypothesis and call a human |

Rules: one change at a time, at most one strength change per 24 hours, no change while a confounder is unresolved.

## 8. Data model (SQLite)

`cases(id, opened_at, status, top_hypothesis, escalations)`, `observations(id, case_id, t, image_path, features_json, sensors_json, diagnosis_json, image_ok)`, `actions(id, case_id, t, type, params_json, executed, source)`, `outcomes(id, case_id, t_before, t_after, outcome, next_step)`. Never delete rows. These logs are the training data for tuning the rule weights later.

## 9. Evaluation plan

1. Unit tests for the engine (prototype: 11 passing).
2. A library of hand-written test cases from plant-expert review: expected top hypothesis and safe action for each. Report agreement.
3. Mg model: per-class metrics, domain-shift test on the overlapping classes, calibration (ECE, temperature scaling).
4. Symptom extractor: test on labelled leaves with known symptoms, report per-feature accuracy.
5. After real cases accumulate: compare the engine's top hypothesis with the confirmed cause (tissue test or expert), and tune the weights.

## 10. Limits to state in the demo

- Only Mg has a trained image model. Other nutrients are rule-based estimates.
- Knowledge-base numbers are assumptions pending expert review.
- Plant recovery takes longer than 2 to 3 days. Those days verify the solution chemistry.
- Mg, Ca and Fe cannot be dosed selectively with A and B. The system alerts the operator.
