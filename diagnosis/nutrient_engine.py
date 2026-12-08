"""Nutrient diagnosis, dosing plan and follow-up logic (DRAFT, rule-based).

Blends: (1) a learned image signal (the Mg-vs-healthy model), (2) colour-symptom features,
(3) leaf position, (4) sensor evidence, into a probability per hypothesis.
All probabilities are ESTIMATES from an assumption-based knowledge base, not measurements.
"""
import math
from pathlib import Path
import tomllib
import warnings

HYP = ["healthy", "N", "P", "K", "Mg", "Ca", "Fe", "other_stress", "other_nutrient"]
MACRO = ["N", "P", "K", "Mg", "Ca", "Fe"]
KB_PATH = Path(__file__).with_name("knowledge_base.toml")


STAGE_INT_TO_NAME = {0: "seedling", 1: "vegetative", 2: "flowering_fruiting"}


def normalize_stage(stage):
    """Normalize stage input (int, float, digit str, or name) to valid stage band name."""
    if isinstance(stage, (int, float)):
        return STAGE_INT_TO_NAME.get(int(stage), "vegetative")
    if isinstance(stage, str):
        if stage.isdigit():
            return STAGE_INT_TO_NAME.get(int(stage), "vegetative")
        stage_clean = stage.lower().strip()
        if stage_clean in ("seedling", "vegetative", "flowering_fruiting"):
            return stage_clean
    return "vegetative"


def load_kb(path=None):
    with open(path or KB_PATH, "rb") as f:
        kb = tomllib.load(f)

    # Attempt to load empirical training priors from config/priors.toml
    try:
        from diagnosis.model_adapter import load_priors
        emp_priors = load_priors()
        if emp_priors is not None:
            kb["meta"]["mg_training_prior"] = emp_priors["mg_training_prior"]
            kb["meta"]["healthy_training_prior"] = emp_priors["healthy_training_prior"]
            kb["meta"]["priors_source"] = "config/priors.toml"
        else:
            kb["meta"]["priors_source"] = "knowledge_base.toml (fallback)"
    except Exception as exc:
        warnings.warn(
            f"Failed to check config/priors.toml ({exc}); using fallback priors from knowledge_base.toml",
            UserWarning,
            stacklevel=2,
        )
        kb["meta"]["priors_source"] = "knowledge_base.toml (fallback)"

    return kb


def _clip(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def _cmp(v, op, t):
    return {"<": v < t, ">": v > t, "<=": v <= t, ">=": v >= t}[op]


def derived_sensors(sensors, stage, kb):
    st_name = normalize_stage(stage)
    tgt = kb["stage_bands"][st_name]["target"]
    tds = sensors.get("tds")
    d = dict(sensors)
    if tds is not None:
        d["tds_gap_pct"] = (tgt - tds) / tgt * 100.0     # positive: below target
        d["tds_over_pct"] = (tds - tgt) / tgt * 100.0    # positive: above target
    return d


def diagnose(ev, kb=None):
    """ev = {image:{p_mg,p_healthy,p_disease,disease_name}, symptoms:{...0..1, affected_fraction},
             position:'old'|'new'|'all'|'unknown', sensors:{ph,tds,water_c,air_c,rh}, stage:str}"""
    kb = kb or load_kb()
    img, sym = ev.get("image", {}), ev.get("symptoms", {})
    pos = ev.get("position", "unknown")
    stage = normalize_stage(ev.get("stage", "vegetative"))
    sens = derived_sensors(ev.get("sensors", {}), stage, kb)

    score = {h: math.log(kb["priors"][h]) for h in HYP}
    why = {h: [] for h in HYP}

    def add(h, label, logf):
        score[h] += logf
        why[h].append((label, logf))

    have_mg = img.get("p_mg") is not None
    for s, x in sym.items():
        if s not in kb["symptom"]:
            continue
        raw_x = _clip(x)
        if raw_x < 0.03:
            continue
        x_eff = min(0.98, raw_x * 2.5) if raw_x < 0.4 else min(0.98, 0.95 + (raw_x - 0.4) * 0.05)
        w = 0.5 if (s == "interveinal" and have_mg) else 1.0   # avoid double counting with the Mg model
        for h in HYP:
            p = kb["symptom"][s][h]
            prob_term = max(1e-9, x_eff * p + (1 - x_eff) * (1 - p))
            add(h, f"symptom:{s}", w * math.log(prob_term))

    af0 = _clip(sym.get("affected_fraction", 0.0))
    free, span, floor = kb["meta"]["healthy_area_free"], kb["meta"]["healthy_area_span"], kb["meta"]["healthy_area_floor"]
    if af0 > free:
        add("healthy", "affected_area", math.log(max(floor, 1 - (af0 - free) / span)))

    if pos in ("old", "new", "all"):
        for h in HYP:
            add(h, f"position:{pos}", math.log(kb["position"][pos][h]))

    if have_mg:
        p = _clip(img["p_mg"], 0.01, 0.99)
        pi = kb["meta"]["mg_training_prior"]
        lr = _clip((p / (1 - p)) / (pi / (1 - pi)), 0.15, 25.0)
        m_scorch = _clip(sym.get("marginal_scorch", 0.0))
        if m_scorch > 0.45 and p < 0.80:
            suppression = max(0.25, 1.0 - (m_scorch - 0.45) / 0.45)
            lr = max(1.0, 1.0 + (lr - 1.0) * suppression) if lr > 1.0 else lr
        add("Mg", "image:Mg model", math.log(lr))
    if img.get("p_healthy") is not None:
        p = _clip(img["p_healthy"], 0.01, 0.99)
        pi = kb["meta"]["healthy_training_prior"]
        lr = _clip((p / (1 - p)) / (pi / (1 - pi)), 0.15, 20.0)
        add("healthy", "image:healthy", math.log(lr))

    fired = []
    for r in kb["sensor_rule"]:
        if all(c[0] in sens and _cmp(sens[c[0]], c[1], c[2]) for c in r["conditions"]):
            fired.append(r["name"])
            for h, f in r["factors"].items():
                add(h, f"sensor:{r['name']}", math.log(f))

    T = kb["meta"]["temperature"]
    m = max(score.values())
    ex = {h: math.exp((score[h] - m) / T) for h in HYP}
    z = sum(ex.values())
    prob = {h: ex[h] / z for h in HYP}

    cap = kb["meta"]["max_displayed_probability"]
    top = max(prob, key=prob.get)
    if prob[top] > cap:
        excess = prob[top] - cap
        others = sum(v for h, v in prob.items() if h != top)
        for h in HYP:
            prob[h] = cap if h == top else prob[h] + excess * prob[h] / others

    ranked = sorted(prob, key=prob.get, reverse=True)
    top, second = ranked[0], ranked[1]
    margin = prob[top] - prob[second]
    conf = "high" if prob[top] >= 0.7 and margin >= 0.3 else ("medium" if prob[top] >= 0.45 else "low")

    def contrib(h):
        d = {}
        for lab, f in why[h]:
            d[lab] = d.get(lab, 0) + f
        return d
    ct, cs = contrib(top), contrib(second)
    reasons = sorted(((ct.get(k, 0) - cs.get(k, 0), k) for k in set(ct) | set(cs)), reverse=True)
    reasons = [k for v, k in reasons if v > 0.1][:3]

    af = _clip(sym.get("affected_fraction", 0.0))
    tier = "mild" if af <= kb["plan"]["severity_mild_max"] else (
        "moderate" if af <= kb["plan"]["severity_moderate_max"] else "severe")
    p_dis = img.get("p_disease")
    p_dis_val = float(p_dis) if p_dis is not None else 0.0
    is_disease = bool(p_dis_val >= kb["meta"]["disease_block_confidence"])

    return {
        "probability_pct": {h: round(100 * prob[h], 1) for h in ranked},
        "top": top, "runner_up": second, "confidence": conf,
        "reasons_for_top": reasons, "sensor_rules_fired": fired,
        "severity": {"tier": tier, "affected_fraction": af, "index_0_100": round(min(100, af * 200))},
        "strength_gap_pct": None if "tds_gap_pct" not in sens else round(sens["tds_gap_pct"], 1),
        "disease_first": is_disease,
        "disease_name": img.get("disease_name"),
        "nutrient_estimate_valid": not is_disease,
        "label": "ESTIMATE from an assumption-based rule model, not a measurement",
    }


def plan_action(diag, sensors, stage, litres, kb=None):
    kb = kb or load_kb()
    P = kb["plan"]
    st_name = normalize_stage(stage)
    band = kb["stage_bands"][st_name]
    ph, tds = sensors.get("ph"), sensors.get("tds")
    acts, hold = [], False

    if diag["disease_first"]:
        acts.append({"type": "INSPECT_DISEASE", "note": f"{diag['disease_name']}: inspect and treat the plant. Nutrient dosing does not treat disease."})
        return {"actions": acts, "hold_nutrient_change": True, "recheck_hours": 24}

    if ph is not None and (ph < P["ph_low"] or ph > P["ph_high"]):
        direction = "DOWN" if ph > P["ph_high"] else "UP"
        acts.append({"type": "PH_CORRECT", "direction": direction,
                     "amount": "TBD: needs your measured ml-per-litre calibration"})
        hold = True
    if sensors.get("water_c", 0) > P["water_hot_c"]:
        acts.append({"type": "WARN", "note": "Water is hot, low oxygen can mimic deficiency. Cool and aerate the reservoir."})
    if tds is not None and (tds - band["target"]) / band["target"] * 100 > P["dilute_over_pct"]:
        water_l = litres * (tds - band["target"]) / band["target"]
        acts.append({"type": "DILUTE", "plain_water_litres": round(water_l, 2)})
        hold = True

    top = diag["top"]
    p_top = diag["probability_pct"][top] / 100
    low_strength = tds is not None and (band["target"] - tds) / band["target"] * 100 > P["tds_tolerance_pct"]
    if not hold and low_strength:
        delta = max(0.0, min(band["target"] - tds, P["step_cap_ppm"], P["tds_ceiling_ppm"] - tds, band["high"] - tds))
        if delta > 0:
            acts.append({"type": "RAISE_STRENGTH", "delta_ppm": round(delta), "from_ppm": tds,
                         "to_ppm": round(tds + delta),
                         "ml_each_stock_A_and_B": round(delta / P["stock_tds_per_ml"] * litres, 1),
                         "reservoir_litres": litres,
                         "reason": "measured solution strength is below the stage target (a measured fact, not a diagnosis)",
                         "note": "approximate; A and B raise all nutrients together"})
    elif not hold and top in MACRO and p_top >= P["act_probability"] and tds is not None:
        gap = max(0.0, band["target"] - tds)
        bump = {"mild": P["bump_mild_ppm"], "moderate": P["bump_moderate_ppm"],
                "severe": P["bump_severe_ppm"]}[diag["severity"]["tier"]]
        if gap > 0:
            delta = gap
        elif diag["severity"]["tier"] != "mild" and p_top >= 0.5:
            delta = bump * min(1.0, p_top / 0.6)
        else:
            delta = 0.0
        delta = max(0.0, min(delta, P["step_cap_ppm"], P["tds_ceiling_ppm"] - tds, band["high"] - tds))
        if delta > 0:
            acts.append({"type": "RAISE_STRENGTH", "delta_ppm": round(delta),
                         "reason": f"symptoms suggest {top} shortage ({round(p_top*100)} percent estimated)",
                         "from_ppm": tds, "to_ppm": round(tds + delta),
                         "ml_each_stock_A_and_B": round(delta / P["stock_tds_per_ml"] * litres, 1),
                         "reservoir_litres": litres,
                         "note": "approximate; A and B raise all nutrients together"})
        if top in kb["supplement_note"]:
            acts.append({"type": "SUPPLEMENT_NEEDED", "nutrient": top, "note": kb["supplement_note"][top]})
    if hold and top in kb["supplement_note"] and p_top >= P["act_probability"]:
        acts.append({"type": "PENDING_SUPPLEMENT", "nutrient": top,
                     "note": "Fix pH or strength first, then re-check. If symptoms persist: " + kb["supplement_note"][top]})
    if not acts:
        acts.append({"type": "MONITOR", "note": "No safe action justified yet. Retake the photo in 24 h."})
    return {"actions": acts, "hold_nutrient_change": hold,
            "recheck_hours": P["chem_check_hours"], "plant_recheck_hours": P["plant_check_hours"]}


def evaluate_followup(before, after, stage, kb=None):
    """before/after = {affected_fraction, tds, ph, image_ok}. Compares chemistry first, then symptom spread."""
    kb = kb or load_kb()
    P = kb["plan"]
    if not after.get("image_ok", True):
        return "inconclusive"
    st_name = normalize_stage(stage)
    tgt = kb["stage_bands"][st_name]["target"]
    chem_ok = abs(after["tds"] - tgt) / tgt * 100 <= P["tds_tolerance_pct"] and P["ph_low"] <= after["ph"] <= P["ph_high"]
    if not chem_ok:
        return "chemistry_not_achieved"
    d = after["affected_fraction"] - before["affected_fraction"]
    if d >= P["worsen_delta"]:
        return "worsening"
    if d <= -P["improve_delta"]:
        return "improving"
    return "stable"


def next_step(outcome, case, kb=None):
    """case = {escalations:int, improving_count:int, hours_since_action:float}."""
    kb = kb or load_kb()
    P = kb["plan"]
    if outcome == "inconclusive":
        return "RETAKE_PHOTO"
    if outcome == "chemistry_not_achieved":
        return "REDOSE_WITHIN_CAPS"
    if outcome == "worsening":
        return "ROLLBACK_TO_BASELINE_AND_CALL_HUMAN"
    if outcome == "improving":
        return "RESOLVED" if case.get("improving_count", 0) >= 1 else "HOLD_AND_RECHECK"
    if case.get("hours_since_action", 0) < P["plant_check_hours"]:
        return "WAIT_FOR_NEW_GROWTH"
    if case.get("escalations", 0) < P["max_escalations"]:
        return "ESCALATE_ONE_STEP"
    return "TRY_NEXT_HYPOTHESIS_AND_CALL_HUMAN"
