import smbus2 as smbus
import time
import glob
import os

def get_water_temp():
    devices = glob.glob("/sys/bus/w1/devices/28-*")
    if not devices:
        return None
    for d in devices:
        w1_file = os.path.join(d, "w1_slave")
        try:
            with open(w1_file, "r") as f:
                content = f.read()
            if "YES" in content:
                temp_raw = float(content.split("\n")[1].split("t=")[-1]) / 1000.0
                return temp_raw
        except Exception:
            pass
    return None

def voltage_to_tds(voltage, temp_c=25.0):
    if voltage < 0.05:
        return 0.0, 0.0
    # Temperature compensation
    coeff = 1.0 + 0.02 * (temp_c - 25.0)
    comp_v = voltage / coeff
    # DFRobot / Standard Hydroponic TDS polynomial
    tds = (133.42 * (comp_v**3) - 255.86 * (comp_v**2) + 857.39 * comp_v) * 0.5
    ec_ms_cm = tds / 500.0  # 500 scale (standard hydroponics)
    return tds, ec_ms_cm

def voltage_to_ph(voltage):
    # Techtonics / DFRobot standard conversion
    # Typical standard calibration for 3.3V/5V ADC:
    # Standard formula: pH = 7.0 + ((V_neutral - V) * 3.5) or 3.5 * V + Offset
    # For Techtonics sensor module calibrated around 2.5V = pH 7:
    # If neutral is ~1.5V or 2.5V:
    # We output the primary standard estimate and the formula used:
    # Standard DFRobot v2: pH = 3.5 * voltage + offset, or pH = 7.0 + (1.5 - voltage) * 3.5
    ph_est_1 = 7.0 + (1.50 - voltage) * 3.5
    # Alternative standard: 2.5V reference:
    ph_est_2 = 7.0 + (2.50 - voltage) * 3.5
    return ph_est_1, ph_est_2

bus = smbus.SMBus(1)
tca = 0x70
ads = 0x48

# Select Channel 3
bus.write_byte(tca, 0x08)
time.sleep(0.02)

print("\n" + "=" * 70)
print(f"{'TIME':^8} | {'pH VOLTS':^10} | {'EST. pH':^10} | {'TDS VOLTS':^10} | {'TDS (ppm)':^11} | {'EC (mS/cm)':^10}")
print("-" * 70)

samples = []
for i in range(10):
    # Read A1 (pH)
    cfg_a1 = 0xD383
    bus.write_i2c_block_data(ads, 0x01, [(cfg_a1 >> 8) & 0xFF, cfg_a1 & 0xFF])
    time.sleep(0.03)
    d = bus.read_i2c_block_data(ads, 0x00, 2)
    raw1 = (d[0] << 8) | d[1]
    if raw1 > 32767: raw1 -= 65536
    v_ph = (raw1 * 4.096) / 32768.0

    # Read A2 (TDS)
    cfg_a2 = 0xE383
    bus.write_i2c_block_data(ads, 0x01, [(cfg_a2 >> 8) & 0xFF, cfg_a2 & 0xFF])
    time.sleep(0.03)
    d = bus.read_i2c_block_data(ads, 0x00, 2)
    raw2 = (d[0] << 8) | d[1]
    if raw2 > 32767: raw2 -= 65536
    v_tds = (raw2 * 4.096) / 32768.0

    w_temp = get_water_temp() or 25.0
    tds_val, ec_val = voltage_to_tds(v_tds, w_temp)
    # Using standard Techtonics/DFRobot offset calibration:
    # V_neutral for 3.3V ADC systems is ~1.50V, slope ~3.5-3.8
    ph_val = 7.0 + (1.50 - v_ph) * 3.5

    samples.append((v_ph, ph_val, v_tds, tds_val, ec_val))
    cur_time = time.strftime("%H:%M:%S")
    print(f"{cur_time:^8} | {v_ph:8.3f} V | {ph_val:9.2f}  | {v_tds:8.3f} V | {tds_val:9.1f} ppm | {ec_val:8.2f}")
    time.sleep(0.5)

bus.write_byte(tca, 0x00)

avg_v_ph = sum(s[0] for s in samples) / len(samples)
avg_ph = sum(s[1] for s in samples) / len(samples)
avg_v_tds = sum(s[2] for s in samples) / len(samples)
avg_tds = sum(s[3] for s in samples) / len(samples)
avg_ec = sum(s[4] for s in samples) / len(samples)

print("=" * 70)
print(f"SUMMARY OF LIVE READINGS:")
print(f"  • TDS Value         : {avg_tds:.1f} ppm (Total Dissolved Solids)")
print(f"  • EC Value          : {avg_ec:.2f} mS/cm ({avg_ec*1000:.0f} uS/cm)")
print(f"  • pH Reading        : {avg_ph:.2f} pH")
w_temp = get_water_temp()
if w_temp:
    print(f"  • Water Temperature : {w_temp:.2f} °C")
else:
    print(f"  • Water Temperature : (Sensor pending 4.7k pull-up resistor on GPIO 4)")
print("=" * 70 + "\n")
