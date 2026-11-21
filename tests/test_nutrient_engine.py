from diagnosis.nutrient_engine import load_kb, diagnose, plan_action, evaluate_followup, next_step, HYP

KB = load_kb()
S = {"ph": 6.0, "tds": 750, "water_c": 24, "rh": 60}


def ev(**kw):
    base = dict(image={}, symptoms={}, position="unknown", sensors=dict(S), stage="vegetative")
    base.update(kw)
    return base


def test_probabilities_sum_to_100():
    d = diagnose(ev(symptoms={"uniform_yellow": 0.8, "affected_fraction": 0.2}), KB)
    assert abs(sum(d["probability_pct"].values()) - 100) < 0.5
    assert set(d["probability_pct"]) == set(HYP)


def test_max_probability_is_capped():
    d = diagnose(ev(image={"p_mg": 0.99}, symptoms={"interveinal": 1.0, "affected_fraction": 0.4},
                    position="old", sensors={"ph": 5.2, "tds": 700}), KB)
    assert max(d["probability_pct"].values()) <= 90.5


def test_old_interveinal_low_ph_with_mg_model_gives_mg():
    d = diagnose(ev(image={"p_mg": 0.8}, symptoms={"interveinal": 0.8, "affected_fraction": 0.2},
                    position="old", sensors={"ph": 5.3, "tds": 740}), KB)
    assert d["top"] == "Mg"


def test_new_interveinal_high_ph_gives_iron():
    d = diagnose(ev(image={"p_mg": 0.2}, symptoms={"interveinal": 0.8, "affected_fraction": 0.15},
                    position="new", sensors={"ph": 7.0, "tds": 760}), KB)
    assert d["top"] == "Fe"


def test_old_uniform_yellow_weak_solution_gives_nitrogen_first():
    d = diagnose(ev(symptoms={"uniform_yellow": 0.9, "affected_fraction": 0.3}, position="old",
                    sensors={"ph": 6.0, "tds": 500}), KB)
    assert d["top"] == "N"


def test_ph_out_of_window_blocks_nutrient_change():
    e = ev(image={"p_mg": 0.8}, symptoms={"interveinal": 0.8, "affected_fraction": 0.2},
           position="old", sensors={"ph": 5.2, "tds": 700})
    p = plan_action(diagnose(e, KB), e["sensors"], "vegetative", 25, KB)
    types = [a["type"] for a in p["actions"]]
    assert "PH_CORRECT" in types and "RAISE_STRENGTH" not in types and p["hold_nutrient_change"]


def test_disease_blocks_dosing():
    e = ev(image={"p_disease": 0.9, "disease_name": "Tomato___Late_blight"}, sensors={"ph": 6.0, "tds": 400})
    p = plan_action(diagnose(e, KB), e["sensors"], "vegetative", 25, KB)
    assert [a["type"] for a in p["actions"]] == ["INSPECT_DISEASE"]


def test_step_cap_and_ceiling_respected():
    e = ev(symptoms={"uniform_yellow": 0.9, "affected_fraction": 0.4}, position="old",
           sensors={"ph": 6.0, "tds": 300})
    p = plan_action(diagnose(e, KB), e["sensors"], "vegetative", 25, KB)
    r = [a for a in p["actions"] if a["type"] == "RAISE_STRENGTH"][0]
    assert r["delta_ppm"] <= KB["plan"]["step_cap_ppm"]
    assert r["to_ppm"] <= KB["plan"]["tds_ceiling_ppm"]
    assert abs(r["ml_each_stock_A_and_B"] - r["delta_ppm"] / 101 * 25) < 0.2


def test_no_dose_when_above_target_and_dilute_when_far_above():
    e = ev(symptoms={"marginal_scorch": 0.8, "affected_fraction": 0.2}, sensors={"ph": 6.0, "tds": 1200})
    p = plan_action(diagnose(e, KB), e["sensors"], "vegetative", 25, KB)
    types = [a["type"] for a in p["actions"]]
    assert "RAISE_STRENGTH" not in types and "DILUTE" in types


def test_followup_outcomes():
    b = {"affected_fraction": 0.2, "tds": 520, "ph": 6.0}
    assert evaluate_followup(b, {"affected_fraction": 0.14, "tds": 750, "ph": 6.0}, "vegetative", KB) == "improving"
    assert evaluate_followup(b, {"affected_fraction": 0.28, "tds": 750, "ph": 6.0}, "vegetative", KB) == "worsening"
    assert evaluate_followup(b, {"affected_fraction": 0.20, "tds": 600, "ph": 6.0}, "vegetative", KB) == "chemistry_not_achieved"
    assert evaluate_followup(b, {"affected_fraction": 0.20, "tds": 750, "ph": 6.0, "image_ok": False}, "vegetative", KB) == "inconclusive"


def test_next_step_rules():
    assert next_step("worsening", {}, KB).startswith("ROLLBACK")
    assert next_step("stable", {"hours_since_action": 60}, KB) == "WAIT_FOR_NEW_GROWTH"
    assert next_step("stable", {"hours_since_action": 130, "escalations": 0}, KB) == "ESCALATE_ONE_STEP"
    assert next_step("stable", {"hours_since_action": 130, "escalations": 2}, KB).startswith("TRY_NEXT")


def test_integer_and_float_stages_work():
    """Stage can be provided as 0, 1, 2 (int/float) matching Decision module and CSV logs."""
    for st in [0, 1, 2, 0.0, 1.0, 2.0, "0", "1", "2"]:
        d = diagnose(ev(stage=st), KB)
        assert d["nutrient_estimate_valid"] is True
        p = plan_action(d, {"ph": 6.0, "tds": 500}, st, 25, KB)
        assert isinstance(p["actions"], list)


def test_none_disease_does_not_crash():
    """Handling of missing or None disease values from image classifier."""
    d = diagnose(ev(image={"p_disease": None, "disease_name": None}), KB)
    assert d["disease_first"] is False
    assert d["nutrient_estimate_valid"] is True
