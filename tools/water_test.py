import smbus2 as smbus
import time
import glob
import os
import subprocess

print("=" * 65)
print(">>> BHOOYAM WATER TANK LIVE SENSOR TEST <<<")
print("=" * 65)

# -------------------------------------------------------------
# 1. 1-Wire Water Temperature (DS18B20 on GPIO 4)
# -------------------------------------------------------------
print("\n1. WATER TEMPERATURE (DS18B20 / GPIO 4):")
try:
    pout = subprocess.check_output(["pinctrl", "get", "4"]).decode().strip()
    print(f"   Pin state: {pout}")
except Exception:
    pass

devices = glob.glob("/sys/bus/w1/devices/28-*")
if devices:
    for d in devices:
        w1_file = os.path.join(d, "w1_slave")
        try:
            with open(w1_file, "r") as f:
                content = f.read()
            if "YES" in content:
                temp_raw = float(content.split("\n")[1].split("t=")[-1]) / 1000.0
                print(f"   [+] SENSOR DETECTED: {os.path.basename(d)}")
                print(f"   [+] LIVE WATER TEMPERATURE: {temp_raw:.2f} °C ({(temp_raw * 9/5) + 32:.1f} °F)")
            else:
                print(f"   [-] Sensor {os.path.basename(d)}: CRC Error (reading corrupted).")
        except Exception as e:
            print(f"   [-] Error reading {w1_file}: {e}")
else:
    print("   [-] No 1-Wire sensor found yet under /sys/bus/w1/devices/.")
    print("       (Verify 4.7k resistor between 3.3V and Data wire, and sensor Red=3.3V, Black=GND)")

# -------------------------------------------------------------
# 2. ADS1115 Analog Sensors (pH & TDS) on TCA9548A Channel 3
# -------------------------------------------------------------
print("\n2. SUBMERGED ANALOG SENSOR READINGS (ADS1115 on TCA Channel 3):")
bus = smbus.SMBus(1)
tca = 0x70
ads = 0x48

# Switch to Channel 3
bus.write_byte(tca, 0x08)
time.sleep(0.02)

mux_configs = [0xC383, 0xD383, 0xE383, 0xF383]

print("   Sampling 5 cycles in water...")
print("   Sample |   A0 (V)   |  A1: pH (V) |  A2: TDS (V)|   A3 (V)   ")
print("   " + "-" * 57)

a1_vals = []
a2_vals = []

for i in range(5):
    volts = []
    for cfg in mux_configs:
        bus.write_i2c_block_data(ads, 0x01, [(cfg >> 8) & 0xFF, cfg & 0xFF])
        time.sleep(0.02)
        data = bus.read_i2c_block_data(ads, 0x00, 2)
        raw = (data[0] << 8) | data[1]
        if raw > 32767:
            raw -= 65536
        volts.append((raw * 4.096) / 32768.0)
    
    a1_vals.append(volts[1])
    a2_vals.append(volts[2])
    print(f"     #{i+1:2d}  |   {volts[0]:.3f} V  |   {volts[1]:.3f} V  |   {volts[2]:.3f} V  |  {volts[3]:.3f} V")
    time.sleep(0.25)

bus.write_byte(tca, 0x00)

avg_a1 = sum(a1_vals) / len(a1_vals)
avg_a2 = sum(a2_vals) / len(a2_vals)

print("\n" + "=" * 65)
print(f"AVERAGE pH (Pin A1) : {avg_a1:.3f} V")
print(f"AVERAGE TDS (Pin A2): {avg_a2:.3f} V")
print("=" * 65 + "\n")
