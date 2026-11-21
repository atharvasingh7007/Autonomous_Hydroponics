"""SYNTHETIC grow-cycle generator for the decision model demo.

IMPORTANT: this is simulated data, not real plant data. It exists so the
random forest pipeline can be built and tested before real logs exist.
Replace it with logged data (same columns) once the tower is running.
"""
import numpy as np
import pandas as pd

STAGE_NAMES = ["seedling", "vegetative", "flowering_fruiting"]
STAGE_TARGET_TDS = [500, 750, 1000]   # draft baseline, added TDS ppm


def stage_of(day):
    return 0 if day < 21 else (1 if day < 50 else 2)


def make_cycle(rng, cid, days=100):
    k = rng.uniform(0.07, 0.11)
    cmax = rng.uniform(5000, 9000)       # cm2 of canopy at full size
    mid = rng.uniform(40, 55)
    tds, ph, prev_canopy, prev_drop, prev_drift = 520.0, 6.0, 20.0, 0.0, 0.0
    rows = []
    for d in range(days):
        canopy = max(10.0, cmax / (1 + np.exp(-k * (d - mid))) * (1 + rng.normal(0, 0.03)))
        water_c = rng.normal(23, 1.5)
        air_c = rng.normal(26, 3)
        rh = float(np.clip(rng.normal(62, 8), 30, 90))
        dli = float(np.clip(rng.normal(20, 5), 5, 35))
        health = float(np.clip(np.round(rng.normal(4.2, 0.6)), 1, 5))
        st = stage_of(d)
        # hidden "physics": nutrient uptake and pH drift grow with canopy, light, warmth
        cons = (3.0 * (canopy / 100) ** 0.8 * (0.5 + 0.5 * dli / 20)
                * (1 + 0.03 * (air_c - 26)) * (1 + 0.05 * (rh - 62) / 10))
        cons = max(0.0, cons * (1 + rng.normal(0, 0.08)) + rng.normal(0, 3))
        drift = max(0.0, 0.05 + 0.12 * canopy / 9000 * (0.7 + 0.3 * dli / 20) + rng.normal(0, 0.02))
        rows.append(dict(cycle=cid, day=d, stage=st, canopy_cm2=canopy,
                         canopy_growth=canopy - prev_canopy, health=health,
                         tds=tds, ph=ph, water_c=water_c, air_c=air_c, rh=rh, dli=dli,
                         prev_tds_drop=prev_drop, prev_ph_drift=prev_drift,
                         tds_drop_24h=cons, ph_drift_24h=drift))
        prev_canopy, prev_drop, prev_drift = canopy, cons, drift
        tds -= cons
        if tds < STAGE_TARGET_TDS[st] - 100:      # baseline rule dosing back to target
            tds = STAGE_TARGET_TDS[st]
        ph += drift
        if ph > 6.3:                              # baseline pH-down dose
            ph = 5.9
    return rows


def make_dataset(n_cycles=40, seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_cycles):
        rows += make_cycle(rng, c)
    return pd.DataFrame(rows)
