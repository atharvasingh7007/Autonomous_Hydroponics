"""Turns a model prediction into a bounded target and a dose. Mirrors spec section 5 and 11."""
STOCK_TDS_PER_ML = 101.0      # guide value, replace with measured value
MAX_STEP_PPM = 100.0
TDS_CEILING = 2500.0
BASELINE = {0: 500.0, 1: 750.0, 2: 1000.0}
MAX_ADJUST = 300.0             # AI may move the target at most this far from baseline
STAGE_NAME_TO_INT = {"seedling": 0, "vegetative": 1, "flowering_fruiting": 2}


def bounded_target(stage, predicted_drop_ppm):
    """Pre-dose slightly for expected uptake, but stay inside bounds."""
    if isinstance(stage, str):
        st_lower = stage.lower().strip()
        if st_lower in STAGE_NAME_TO_INT:
            st_idx = STAGE_NAME_TO_INT[st_lower]
        elif st_lower.isdigit():
            st_idx = int(st_lower)
        else:
            st_idx = 1
    else:
        st_idx = int(stage)
    base = BASELINE.get(st_idx, 750.0)
    t = base + 0.5 * float(predicted_drop_ppm)
    t = min(max(t, base - MAX_ADJUST), base + MAX_ADJUST)
    return min(t, TDS_CEILING)


def dose_ml_each(target, current, reservoir_l):
    """ml of EACH stock (A and B) for one step. Zero if at or above target."""
    gap = min(max(float(target) - float(current), 0.0), MAX_STEP_PPM)
    return float(gap / STOCK_TDS_PER_ML * max(0.0, float(reservoir_l)))
