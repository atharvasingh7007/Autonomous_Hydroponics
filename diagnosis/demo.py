import json
from nutrient_engine import load_kb, diagnose, plan_action, evaluate_followup, next_step

kb = load_kb()
cases = {
 "1 Old leaves yellow all over, weak solution": dict(
    image={"p_mg": 0.10, "p_healthy": 0.10}, symptoms={"uniform_yellow": 0.8, "affected_fraction": 0.25},
    position="old", sensors={"ph": 6.0, "tds": 520, "water_c": 24, "rh": 60}, stage="vegetative"),
 "2 Old leaves yellow between veins, pH low, Mg model positive": dict(
    image={"p_mg": 0.75, "p_healthy": 0.05}, symptoms={"interveinal": 0.8, "affected_fraction": 0.20},
    position="old", sensors={"ph": 5.3, "tds": 740, "water_c": 24, "rh": 60}, stage="vegetative"),
 "3 Young leaves yellow between veins, pH high": dict(
    image={"p_mg": 0.20}, symptoms={"interveinal": 0.8, "affected_fraction": 0.15},
    position="new", sensors={"ph": 7.0, "tds": 760, "water_c": 24, "rh": 60}, stage="vegetative"),
 "4 Same yellowing but pH fine and strength fine": dict(
    image={"p_mg": 0.10}, symptoms={"uniform_yellow": 0.8, "affected_fraction": 0.25},
    position="all", sensors={"ph": 6.1, "tds": 760, "water_c": 29, "rh": 55}, stage="vegetative"),
 "5 Disease detected": dict(
    image={"p_disease": 0.9, "disease_name": "Tomato___Late_blight"}, symptoms={"affected_fraction": 0.3},
    position="unknown", sensors={"ph": 6.0, "tds": 750}, stage="vegetative"),
}
for name, ev in cases.items():
    d = diagnose(ev, kb)
    p = plan_action(d, ev["sensors"], ev["stage"], 25, kb)
    print("=" * 70); print(name)
    print("probabilities %:", dict(list(d["probability_pct"].items())[:4]), "| valid:", d["nutrient_estimate_valid"])
    print("top:", d["top"], "| confidence:", d["confidence"], "| severity:", d["severity"]["tier"],
          "| strength gap %:", d["strength_gap_pct"])
    print("why:", d["reasons_for_top"])
    for a in p["actions"]:
        print("action:", json.dumps(a))
print("=" * 70)
b = {"affected_fraction": 0.20, "tds": 520, "ph": 6.0}
for label, a in {"after: spread stopped, chemistry reached": {"affected_fraction": 0.20, "tds": 745, "ph": 6.0},
                 "after: smaller area": {"affected_fraction": 0.14, "tds": 750, "ph": 6.0},
                 "after: area grew": {"affected_fraction": 0.28, "tds": 750, "ph": 6.1},
                 "after: TDS not reached": {"affected_fraction": 0.20, "tds": 600, "ph": 6.0}}.items():
    o = evaluate_followup(b, a, "vegetative", kb)
    print(label, "->", o, "->", next_step(o, {"escalations": 0, "hours_since_action": 60}, kb))
