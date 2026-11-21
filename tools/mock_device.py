"""Mock ESP32 / Raspberry Pi Hardware Simulator for Hydroponics AI.

Simulates an IoT tower controller:
  - Posts real-time telemetry every 3 seconds to POST /api/device/telemetry
  - Authenticates with X-Device-Key header
  - Polls GET /api/device/commands for pending dosing or actuator commands
  - Executes commands, updates internal sensor state (e.g. TDS rises when dosed),
    sends POST /api/device/ack and POST /api/device/dose-events
  - Supports 5 preset agronomic scenarios:
      1. normal: Target conditions (pH 6.0, TDS 750, 21°C water, 60% RH)
      2. low_tds: Depleted reservoir (TDS ~480 ppm, triggers nutrient replenishment)
      3. high_ph: Alkaline drift (pH ~7.4, triggers lockout warning & pH Down)
      4. hot_water: Warm reservoir (27.5°C water, triggers low dissolved O2 alert)
      5. high_humidity: Humid microclimate (85% RH, triggers fungal spore risk)
  - Periodically streams camera frames from test split to POST /api/device/frame
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import glob
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, Optional
import urllib.error
import urllib.request

DEFAULT_URL = "http://localhost:8000"
DEFAULT_KEY = "hydro_demo_device_key_2026"
DEFAULT_DEVICE_ID = "esp32_tower_01"

SCENARIO_PROFILES = {
    "normal": {
        "ph": 6.0,
        "tds": 750.0,
        "water_c": 21.2,
        "air_c": 23.4,
        "rh": 61.5,
        "lux": 28000.0,
        "desc": "Target conditions (balanced nutrition and climate)",
    },
    "low_tds": {
        "ph": 6.1,
        "tds": 485.0,
        "water_c": 21.0,
        "air_c": 23.0,
        "rh": 60.0,
        "lux": 28000.0,
        "desc": "Low nutrient strength (TDS ~485 ppm, below stage target 750 ppm)",
    },
    "high_ph": {
        "ph": 7.45,
        "tds": 755.0,
        "water_c": 21.5,
        "air_c": 23.2,
        "rh": 59.0,
        "lux": 28000.0,
        "desc": "Alkaline drift (pH ~7.45, risks Fe/P/micro-nutrient lockout)",
    },
    "hot_water": {
        "ph": 6.2,
        "tds": 745.0,
        "water_c": 27.8,
        "air_c": 28.5,
        "rh": 63.0,
        "lux": 31000.0,
        "desc": "Warm water (27.8°C, low dissolved oxygen, root rot risk)",
    },
    "high_humidity": {
        "ph": 6.0,
        "tds": 750.0,
        "water_c": 21.0,
        "air_c": 24.2,
        "rh": 86.5,
        "lux": 22000.0,
        "desc": "High canopy humidity (86.5% RH, fungal spore germination risk)",
    },
}


class MockDevice:
    def __init__(
        self,
        base_url: str = DEFAULT_URL,
        device_key: str = DEFAULT_KEY,
        device_id: str = DEFAULT_DEVICE_ID,
        scenario: str = "normal",
        reservoir_litres: float = 100.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.device_key = device_key
        self.device_id = device_id
        self.scenario = scenario if scenario in SCENARIO_PROFILES else "normal"
        self.reservoir_litres = reservoir_litres

        # Initialize sensor state from profile
        profile = SCENARIO_PROFILES[self.scenario]
        self.ph = profile["ph"]
        self.tds = profile["tds"]
        self.water_c = profile["water_c"]
        self.air_c = profile["air_c"]
        self.rh = profile["rh"]
        self.lux = profile["lux"]
        self.battery_v = 12.4
        self.step = 0

    def set_scenario(self, scenario_name: str) -> None:
        """Dynamically switch current scenario."""
        if scenario_name in SCENARIO_PROFILES:
            self.scenario = scenario_name
            profile = SCENARIO_PROFILES[scenario_name]
            self.ph = profile["ph"]
            self.tds = profile["tds"]
            self.water_c = profile["water_c"]
            self.air_c = profile["air_c"]
            self.rh = profile["rh"]
            self.lux = profile["lux"]
            print(f"[{self.device_id}] Switched scenario to: '{scenario_name}' ({profile['desc']})")

    def _http_request(
        self,
        endpoint: str,
        method: str = "GET",
        data: Optional[Dict[str, Any]] = None,
        raw_body: Optional[bytes] = None,
        content_type: str = "application/json",
    ) -> Optional[Dict[str, Any]]:
        """Send HTTP request with X-Device-Key authentication."""
        url = f"{self.base_url}{endpoint}"
        headers = {
            "X-Device-Key": self.device_key,
            "User-Agent": f"HydroMockDevice/{self.device_id}",
        }

        body = None
        if data is not None:
            body = json.dumps(data).encode("utf-8")
            headers["Content-Type"] = "application/json"
        elif raw_body is not None:
            body = raw_body
            headers["Content-Type"] = content_type

        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                resp_bytes = resp.read()
                if resp_bytes:
                    return json.loads(resp_bytes.decode("utf-8"))
                return {}
        except urllib.error.HTTPError as err:
            err_body = err.read().decode("utf-8", errors="replace")
            print(f"[{self.device_id}] HTTP {err.code} on {endpoint}: {err_body}")
            return None
        except Exception as exc:
            print(f"[{self.device_id}] Connection error on {endpoint}: {exc}")
            return None

    def post_telemetry(self) -> bool:
        """Publish sensor readings to backend."""
        self.step += 1
        now_iso = datetime.now(timezone.utc).isoformat()

        # Add slight natural sensor drift / jitter (+- 0.5%)
        jitter_ph = random.uniform(-0.02, 0.02)
        jitter_tds = random.uniform(-2.0, 2.0)
        jitter_temp = random.uniform(-0.1, 0.1)
        jitter_rh = random.uniform(-0.4, 0.4)
        jitter_lux = random.uniform(-150.0, 150.0)

        payload = {
            "device_id": self.device_id,
            "timestamp": now_iso,
            "ph": round(self.ph + jitter_ph, 2),
            "tds": round(self.tds + jitter_tds, 1),
            "water_c": round(self.water_c + jitter_temp, 1),
            "air_c": round(self.air_c + jitter_temp, 1),
            "rh": round(self.rh + jitter_rh, 1),
            "lux": round(self.lux + jitter_lux, 0),
            "battery_v": round(self.battery_v - (self.step * 0.0001), 2),
        }

        res = self._http_request("/api/device/telemetry", method="POST", data=payload)
        if res:
            print(
                f"[{self.device_id}] Telemetry: pH={payload['ph']}, TDS={payload['tds']}ppm, "
                f"Water={payload['water_c']}C, Air={payload['air_c']}C, RH={payload['rh']}%, Lux={payload['lux']}"
            )
            return True
        return False

    def poll_and_execute_commands(self) -> int:
        """Poll for pending commands and actuate simulated dosing pumps."""
        res = self._http_request("/api/device/commands", method="GET")
        if not res or not isinstance(res, dict):
            return 0

        commands = res.get("commands", [])
        if not commands:
            return 0

        executed = 0
        for cmd in commands:
            cmd_id = cmd.get("command_id")
            action = cmd.get("action")
            payload = cmd.get("payload", {})
            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except Exception:
                    payload = {}

            print(f"[{self.device_id}] >>> RECEIVED COMMAND: {action} (ID: {cmd_id})")

            # Simulate pump actuation
            pump_a = float(payload.get("pump_A_ml", 0.0))
            pump_b = float(payload.get("pump_B_ml", 0.0))
            duration_ms = int(payload.get("duration_ms", 3000))
            # Quick scaled execution delay
            sleep_sec = min(2.0, duration_ms / 1000.0)
            time.sleep(sleep_sec)

            now_iso = datetime.now(timezone.utc).isoformat()

            # Update simulated physics
            if action == "RAISE_STRENGTH" and (pump_a > 0 or pump_b > 0):
                # Standard A+B formula: 1 ml per 100L adds ~1.01 ppm
                # (101 ppm per ml per 100L)
                ppm_increase = (pump_a * 101.0) / max(1.0, self.reservoir_litres)
                self.tds += ppm_increase
                print(
                    f"[{self.device_id}] [PUMP] Dispensed {pump_a:.1f} ml Stock A and {pump_b:.1f} ml Stock B. "
                    f"TDS increased by {ppm_increase:.1f} ppm -> New TDS: {self.tds:.1f} ppm"
                )

                # Send Dose Events for both pumps
                self._http_request(
                    "/api/device/dose-events",
                    method="POST",
                    data={
                        "device_id": self.device_id,
                        "command_id": cmd_id,
                        "timestamp": now_iso,
                        "pump": "pump_A",
                        "volume_ml": pump_a,
                        "duration_ms": duration_ms // 2,
                        "status": "SUCCESS",
                    },
                )
                self._http_request(
                    "/api/device/dose-events",
                    method="POST",
                    data={
                        "device_id": self.device_id,
                        "command_id": cmd_id,
                        "timestamp": now_iso,
                        "pump": "pump_B",
                        "volume_ml": pump_b,
                        "duration_ms": duration_ms // 2,
                        "status": "SUCCESS",
                    },
                )

            elif action == "PH_CORRECT":
                direction = payload.get("direction", "DOWN")
                if direction == "DOWN":
                    self.ph = max(5.5, self.ph - 0.4)
                    print(f"[{self.device_id}] [PUMP] Dispensed pH DOWN. New pH: {self.ph:.2f}")
                else:
                    self.ph = min(6.8, self.ph + 0.4)
                    print(f"[{self.device_id}] [PUMP] Dispensed pH UP. New pH: {self.ph:.2f}")

                self._http_request(
                    "/api/device/dose-events",
                    method="POST",
                    data={
                        "device_id": self.device_id,
                        "command_id": cmd_id,
                        "timestamp": now_iso,
                        "pump": "ph_adjuster",
                        "volume_ml": 5.0,
                        "duration_ms": 1500,
                        "status": "SUCCESS",
                    },
                )

            # Acknowledge execution completion
            ack_res = self._http_request(
                "/api/device/ack",
                method="POST",
                data={
                    "command_id": cmd_id,
                    "device_id": self.device_id,
                    "status": "OK",
                    "duration_ms": duration_ms,
                    "error_message": None,
                },
            )
            print(f"[{self.device_id}] Acknowledged command {cmd_id} (Status: OK)")
            executed += 1

        return executed

    def upload_sample_frame(self) -> bool:
        """Upload a sample camera image to POST /api/device/frame."""
        test_images = glob.glob("data/unified12/test/*/*.jpg") + glob.glob("data/unified12/test/*/*.JPG")
        if not test_images:
            return False

        sample_path = random.choice(test_images)
        try:
            with open(sample_path, "rb") as f:
                img_bytes = f.read()
            self._http_request(
                "/api/device/frame",
                method="POST",
                raw_body=img_bytes,
                content_type="image/jpeg",
            )
            return True
        except Exception as exc:
            print(f"[{self.device_id}] Failed to upload frame: {exc}")
            return False


def main():
    parser = argparse.ArgumentParser(description="Hydroponics AI Mock Hardware Device (ESP32/Pi)")
    parser.add_argument("--url", default=DEFAULT_URL, help="Backend API base URL")
    parser.add_argument("--key", default=DEFAULT_KEY, help="Device API authentication key")
    parser.add_argument("--device-id", default=DEFAULT_DEVICE_ID, help="Hardware device identifier")
    parser.add_argument(
        "--scenario",
        default="normal",
        choices=list(SCENARIO_PROFILES.keys()),
        help="Initial simulated scenario",
    )
    parser.add_argument("--interval", type=float, default=3.0, help="Telemetry reporting interval (seconds)")
    parser.add_argument("--send-frames", action="store_true", help="Periodically upload camera frames")
    parser.add_argument("--once", action="store_true", help="Run a single cycle and exit (for testing)")
    args = parser.parse_args()

    print("=" * 65)
    print(f" HYDROPONICS AI — HARDWARE MOCK DEVICE ({args.device_id})")
    print(f" Target API URL : {args.url}")
    print(f" Scenario       : {args.scenario} ({SCENARIO_PROFILES[args.scenario]['desc']})")
    print(f" Poll Interval  : {args.interval}s")
    print("=" * 65)

    device = MockDevice(
        base_url=args.url,
        device_key=args.key,
        device_id=args.device_id,
        scenario=args.scenario,
    )

    frame_counter = 0
    try:
        while True:
            # 1. Post telemetry
            device.post_telemetry()

            # 2. Poll & execute commands
            device.poll_and_execute_commands()

            # 3. Optional frame upload every 10 cycles (~30s)
            if args.send_frames:
                frame_counter += 1
                if frame_counter % 10 == 0:
                    device.upload_sample_frame()

            if args.once:
                break

            time.sleep(args.interval)
    except KeyboardInterrupt:
        print(f"\n[{args.device_id}] Stopped by user. Exiting cleanly.")


if __name__ == "__main__":
    main()
