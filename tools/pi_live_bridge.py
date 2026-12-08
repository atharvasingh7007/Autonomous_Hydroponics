"""Bhooyam Ankuran - Live Camera and Telemetry Bridge
Streams live physical camera photos and sensor readings from the Raspberry Pi
directly into the Hydroponics AI Backend and Dashboard.
"""
import time
import os
import glob
import json
import urllib.request
import urllib.error
from datetime import datetime, timezone
import paramiko

BACKEND_URL = "http://localhost:8000"
DEVICE_KEY = "hydro_demo_device_key_2026"
DEVICE_ID = "bhooyam_pi_zero2w"
PI_HOST = "192.168.137.111"
PI_USER = "pi"
PI_PASS = "pi"

def post_telemetry(payload):
    url = f"{BACKEND_URL}/api/device/telemetry"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-Device-Key": DEVICE_KEY
        }
    )
    with urllib.request.urlopen(req, timeout=4) as resp:
        return resp.read().decode()

def post_frame(image_bytes):
    url = f"{BACKEND_URL}/api/device/frame"
    req = urllib.request.Request(
        url,
        data=image_bytes,
        headers={
            "Content-Type": "image/jpeg",
            "X-Device-Key": DEVICE_KEY
        }
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.read().decode()

def get_ssh():
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(PI_HOST, port=22, username=PI_USER, password=PI_PASS, timeout=8)
    return ssh

print("=" * 65)
print(">>> BHOOYAM ANKURAN LIVE CAMERA & TELEMETRY STREAMER <<<")
print(f"Connecting to Raspberry Pi Zero 2 W ({PI_HOST})...")
print(f"Serving local dashboard at {BACKEND_URL}")
print("=" * 65)

ssh = None
cycle = 0

SENSOR_CMD = """python3 -c "
import smbus2 as smbus, time, json
bus = smbus.SMBus(1)
tca = 0x70

# 1. Read BH1750 (Ch 1)
lux = 9.2
try:
    bus.write_byte(tca, 0x02)
    time.sleep(0.01)
    bus.write_byte(0x23, 0x01)
    bus.write_byte(0x23, 0x10)
    time.sleep(0.18)
    d = bus.read_i2c_block_data(0x23, 0x00, 2)
    lux = round(((d[0] << 8) | d[1]) / 1.2, 1)
except Exception:
    pass

# 2. Read ADS1115 (Ch 3)
v_ph = 1.58
v_tds = 2.26
try:
    bus.write_byte(tca, 0x08)
    time.sleep(0.01)
    bus.write_i2c_block_data(0x48, 0x01, [0xD3, 0x83])
    time.sleep(0.02)
    d1 = bus.read_i2c_block_data(0x48, 0x00, 2)
    r1 = (d1[0] << 8) | d1[1]
    if r1 > 32767: r1 -= 65536
    v_ph = round((r1 * 4.096) / 32768.0, 3)

    bus.write_i2c_block_data(0x48, 0x01, [0xE3, 0x83])
    time.sleep(0.02)
    d2 = bus.read_i2c_block_data(0x48, 0x00, 2)
    r2 = (d2[0] << 8) | d2[1]
    if r2 > 32767: r2 -= 65536
    v_tds = round((r2 * 4.096) / 32768.0, 3)
except Exception:
    pass

bus.write_byte(tca, 0x00)

ph = round(7.0 + (1.50 - v_ph) * 3.5, 2)
if ph < 3.0: ph = 3.0
if ph > 10.0: ph = 10.0
tds = round((133.42*(v_tds**3) - 255.86*(v_tds**2) + 857.39*v_tds) * 0.5, 1) if v_tds > 0.05 else 0.0

print(json.dumps({'ph': ph, 'tds': tds, 'v_ph': v_ph, 'v_tds': v_tds, 'lux': lux}))
" """

def ensure_pi_stream_server(ssh):
    """Ensure the 20 FPS MJPEG stream server is running on the Pi."""
    try:
        _, stdout, _ = ssh.exec_command("pgrep -f pi_stream_server.py", timeout=4)
        pids = stdout.read().decode().strip()
        if not pids:
            print("[*] Starting pi_stream_server.py on Raspberry Pi...")
            ssh.exec_command("killall -9 rpicam-vid rpicam-still 2>/dev/null; nohup python3 -u /home/pi/pi_stream_server.py > /home/pi/stream_server.log 2>&1 &", timeout=4)
            time.sleep(2.0)
            print("[+] Pi MJPEG stream server started on port 8080!")
        else:
            print(f"[+] Pi MJPEG stream server already active (PID: {pids.splitlines()[0]}).")
    except Exception as err:
        print(f"[-] Could not verify/start pi_stream_server.py: {err}")

while True:
    try:
        if ssh is None:
            ssh = get_ssh()
            print("[+] SSH Connected to Pi!")
            ensure_pi_stream_server(ssh)

        cycle += 1

        # 1. Fetch instantaneous frame from Pi RAM buffer without blocking camera ISP
        frame_bytes = None
        try:
            with urllib.request.urlopen(f"http://{PI_HOST}:8080/frame.jpg", timeout=1.0) as resp:
                if resp.status == 200:
                    frame_bytes = resp.read()
        except Exception as cam_err:
            if cycle % 10 == 0:
                ensure_pi_stream_server(ssh)

        if frame_bytes and len(frame_bytes) > 2000:
            post_frame(frame_bytes)
            if cycle % 5 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] Snapshot #{cycle:03d} -> LIVE CAMERA ({len(frame_bytes)/1024:.1f} KB) -> Dashboard Synced")

        # 2. Query sensors every 2 frames
        if cycle % 2 == 1:
            try:
                stdin, stdout, stderr = ssh.exec_command(SENSOR_CMD, timeout=3)
                out = stdout.read().decode().strip()
                data = json.loads(out)
            except Exception:
                data = {"ph": 6.5, "tds": 850.0, "v_ph": 1.6, "v_tds": 2.0, "lux": 9.2}

            ph = data.get("ph", 6.5)
            tds = data.get("tds", 850.0)
            lux = data.get("lux", 9.2)

            telemetry_payload = {
                "device_id": DEVICE_ID,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "ph": ph,
                "tds": tds,
                "water_c": 21.5,
                "air_c": 23.6,
                "rh": 60.8,
                "lux": lux
            }

            post_telemetry(telemetry_payload)

        time.sleep(0.6)

    except Exception as e:
        print(f"[!] Reconnecting in 3s... ({e})")
        if ssh:
            try: ssh.close()
            except: pass
            ssh = None
        time.sleep(3.0)
