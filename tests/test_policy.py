"""Unit tests for decision/policy.py — covers ALL safety limits from spec section 11.

Safety limits tested here (never weaken or remove):
  - Dose step cap: max ~100 ppm change per step
  - TDS ceiling: target never above 2500 ppm
  - AI authority band: target must stay within MAX_ADJUST of the stage baseline
  - No dose when current TDS is at or above target
  - pH window enforcement is noted but lives on the ESP32; policy deals with TDS only

Run:
  python -m pytest tests/test_policy.py -v
  (from the hydro-ml/ directory)
"""
import sys
import os
import pytest

# Allow importing from decision/ without installing as a package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "decision"))

from policy import (
    bounded_target,
    dose_ml_each,
    STOCK_TDS_PER_ML,
    MAX_STEP_PPM,
    TDS_CEILING,
    BASELINE,
    MAX_ADJUST,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

ALL_STAGES = list(BASELINE.keys())


# ---------------------------------------------------------------------------
# bounded_target — AI authority band and TDS ceiling
# ---------------------------------------------------------------------------

class TestBoundedTarget:
    """Target returned by the AI must stay inside the allowed band and the ceiling."""

    def test_target_never_exceeds_ceiling(self):
        """Spec §11: TDS ceiling — target never above 2500 ppm."""
        for stage in ALL_STAGES:
            # A very large positive predicted drop would push the target up
            t = bounded_target(stage, predicted_drop_ppm=5000)
            assert t <= TDS_CEILING, (
                f"Stage {stage}: target {t} exceeded TDS_CEILING {TDS_CEILING}"
            )

    def test_target_never_above_baseline_plus_max_adjust(self):
        """AI may only move the target within the allowed band (baseline ± MAX_ADJUST)."""
        for stage in ALL_STAGES:
            baseline = BASELINE[stage]
            t = bounded_target(stage, predicted_drop_ppm=5000)
            assert t <= baseline + MAX_ADJUST + 1e-9, (
                f"Stage {stage}: target {t} exceeded baseline+MAX_ADJUST "
                f"({baseline + MAX_ADJUST})"
            )

    def test_target_never_below_baseline_minus_max_adjust(self):
        """AI may only move the target within the allowed band (baseline ± MAX_ADJUST)."""
        for stage in ALL_STAGES:
            baseline = BASELINE[stage]
            t = bounded_target(stage, predicted_drop_ppm=-5000)
            assert t >= baseline - MAX_ADJUST - 1e-9, (
                f"Stage {stage}: target {t} below baseline-MAX_ADJUST "
                f"({baseline - MAX_ADJUST})"
            )

    def test_zero_drop_returns_near_baseline(self):
        """With no predicted drop, target should be exactly the baseline."""
        for stage in ALL_STAGES:
            t = bounded_target(stage, predicted_drop_ppm=0)
            assert abs(t - BASELINE[stage]) < 1e-9, (
                f"Stage {stage}: expected baseline {BASELINE[stage]}, got {t}"
            )

    def test_ceiling_clamps_stage2_at_high_drop(self):
        """Even for flowering_fruiting (baseline 1000), ceiling must hold at 2500."""
        # stage 2 baseline=1000; MAX_ADJUST=300 so unclamped could be 1150; ceiling=2500
        # This specifically tests a large value
        t = bounded_target(2, predicted_drop_ppm=1e6)
        assert t <= TDS_CEILING

    def test_target_type_is_float(self):
        """target should always be a float (not accidentally an int)."""
        for stage in ALL_STAGES:
            t = bounded_target(stage, predicted_drop_ppm=50)
            assert isinstance(t, float), f"Stage {stage}: expected float, got {type(t)}"

    def test_float_and_string_stage_inputs(self):
        """bounded_target must accept float, digit strings, or string stage names without crashing."""
        assert bounded_target(0.0, 0) == 500.0
        assert bounded_target(1.0, 0) == 750.0
        assert bounded_target("vegetative", 0) == 750.0
        assert bounded_target("flowering_fruiting", 0) == 1000.0


# ---------------------------------------------------------------------------
# dose_ml_each — step cap and no-dose-when-above-target
# ---------------------------------------------------------------------------

class TestDoseMlEach:
    """Dose volume must be zero when at/above target and must respect the step cap."""

    def test_no_dose_when_current_equals_target(self):
        """Spec §11: If current TDS is at target, no dose."""
        ml = dose_ml_each(target=1000, current=1000, reservoir_l=25)
        assert ml == 0.0, f"Expected 0.0, got {ml}"

    def test_no_dose_when_current_above_target(self):
        """Spec §11: If current TDS is above target, do not dose (raise OVER_TARGET)."""
        ml = dose_ml_each(target=1000, current=1200, reservoir_l=25)
        assert ml == 0.0, (
            f"Expected 0.0 (no dose when above target), got {ml}"
        )

    def test_dose_positive_when_below_target(self):
        """Normal case: current below target should give a positive dose."""
        ml = dose_ml_each(target=1000, current=800, reservoir_l=25)
        assert ml > 0.0, f"Expected positive dose, got {ml}"

    def test_step_cap_limits_single_dose(self):
        """Spec §11: Max ~100 ppm change per step — no single dose may exceed this."""
        # Large deficit: target 1000, current 200 → raw gap 800 ppm > MAX_STEP_PPM
        ml = dose_ml_each(target=1000, current=200, reservoir_l=25)
        # Max ppm we should ever dose in one step is MAX_STEP_PPM
        max_ml = MAX_STEP_PPM / STOCK_TDS_PER_ML * 25
        assert ml <= max_ml + 1e-9, (
            f"Dose {ml:.3f} mL exceeded step-cap limit {max_ml:.3f} mL"
        )

    def test_step_cap_various_reservoirs(self):
        """Step cap must hold regardless of reservoir size."""
        for vol in [10, 25, 50, 100]:
            ml = dose_ml_each(target=2500, current=100, reservoir_l=vol)
            max_ml = MAX_STEP_PPM / STOCK_TDS_PER_ML * vol
            assert ml <= max_ml + 1e-9, (
                f"Vol {vol}L: dose {ml:.3f} mL exceeded cap {max_ml:.3f} mL"
            )

    def test_small_gap_doses_correctly(self):
        """For a gap smaller than the step cap, dose matches the gap exactly."""
        gap = 50.0  # ppm, below MAX_STEP_PPM
        reservoir_l = 25
        expected_ml = gap / STOCK_TDS_PER_ML * reservoir_l
        ml = dose_ml_each(target=1000, current=950, reservoir_l=reservoir_l)
        assert abs(ml - expected_ml) < 1e-9, (
            f"Expected {expected_ml:.4f} mL, got {ml:.4f} mL"
        )

    def test_dose_zero_for_tiny_reservoir(self):
        """Dose can be zero for zero reservoir (edge case, no crash)."""
        ml = dose_ml_each(target=1000, current=800, reservoir_l=0)
        assert ml == 0.0

    def test_no_negative_dose(self):
        """Dose must never be negative (no pumping out)."""
        ml = dose_ml_each(target=100, current=5000, reservoir_l=25)
        assert ml >= 0.0, f"Got negative dose: {ml}"


# ---------------------------------------------------------------------------
# Combined policy scenario: simulate spec §11 invariants end-to-end
# ---------------------------------------------------------------------------

class TestPolicySafetyInvariants:
    """End-to-end scenario checks that mirror spec section 11."""

    def test_at_ceiling_no_dose_possible(self):
        """When TDS is already at the ceiling, no dose should be issued."""
        for stage in ALL_STAGES:
            t = bounded_target(stage, predicted_drop_ppm=1e6)
            # Even if target is at ceiling, current at ceiling → no dose
            ml = dose_ml_each(t, current=TDS_CEILING, reservoir_l=25)
            assert ml == 0.0, (
                f"Stage {stage}: dose {ml} mL issued at TDS ceiling"
            )

    def test_target_valid_for_all_stages(self):
        """bounded_target must return a value in [BASELINE−MAX_ADJUST, TDS_CEILING] for all stages."""
        for stage in ALL_STAGES:
            for drop in [-5000, -100, 0, 100, 5000]:
                t = bounded_target(stage, drop)
                assert BASELINE[stage] - MAX_ADJUST - 1e-9 <= t <= TDS_CEILING + 1e-9, (
                    f"Stage {stage}, drop {drop}: target {t} out of valid range"
                )

    def test_sequential_step_cap_accumulation(self):
        """Simulating 10 sequential steps: each step must be ≤ MAX_STEP_PPM and accumulate sensibly."""
        tds = 500.0
        target = 1000.0
        reservoir_l = 25
        for _ in range(10):
            ml = dose_ml_each(target, tds, reservoir_l)
            ppm_added = ml * STOCK_TDS_PER_ML / reservoir_l
            assert ppm_added <= MAX_STEP_PPM + 1e-9, (
                f"Step added {ppm_added:.2f} ppm, exceeding cap {MAX_STEP_PPM}"
            )
            tds += ppm_added
            if tds >= target:
                break

    def test_over_target_never_doses(self):
        """No dose must ever be produced when current > target (spec: raise OVER_TARGET, not dose)."""
        for stage in ALL_STAGES:
            t = bounded_target(stage, predicted_drop_ppm=50)
            # Push current 1 ppm above target
            ml = dose_ml_each(t, current=t + 1, reservoir_l=25)
            assert ml == 0.0, (
                f"Stage {stage}: got dose {ml} mL when current is above target"
            )
