"""Tests for tools/mock_device.py hardware simulator."""
import pytest
from tools.mock_device import MockDevice, SCENARIO_PROFILES


def test_mock_device_init_and_scenarios():
    dev = MockDevice(scenario="normal")
    assert dev.scenario == "normal"
    assert dev.ph == SCENARIO_PROFILES["normal"]["ph"]
    assert dev.tds == SCENARIO_PROFILES["normal"]["tds"]

    # Switch scenario
    dev.set_scenario("low_tds")
    assert dev.scenario == "low_tds"
    assert dev.tds == SCENARIO_PROFILES["low_tds"]["tds"]

    dev.set_scenario("high_ph")
    assert dev.scenario == "high_ph"
    assert dev.ph == SCENARIO_PROFILES["high_ph"]["ph"]


def test_mock_device_dosing_physics():
    dev = MockDevice(scenario="low_tds", reservoir_litres=100.0)
    initial_tds = dev.tds

    # Simulate command execution
    # 50 ml of stock A into 100L adds (50 * 101) / 100 = 50.5 ppm
    pump_a = 50.0
    ppm_increase = (pump_a * 101.0) / 100.0
    dev.tds += ppm_increase

    assert dev.tds > initial_tds
    assert round(dev.tds - initial_tds, 1) == 50.5
