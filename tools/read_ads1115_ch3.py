import smbus2 as smbus
import time

bus = smbus.SMBus(1)
tca = 0x70
ads = 0x48

# Enable Channel 3 on TCA9548A (bit 3 -> 0x08)
bus.write_byte(tca, 0x08)
time.sleep(0.02)

channels = {
    0: "A0",
    1: "A1 (pH Sensor)",
    2: "A2 (Target Sensor / EC?)",
    3: "A3 (Target Sensor / Traced?)",
}

# Single-ended inputs, FSR = +-4.096V
mux_configs = {
    0: 0xC383, # A0 vs GND
    1: 0xD383, # A1 vs GND
    2: 0xE383, # A2 vs GND
    3: 0xF383, # A3 vs GND
}

print("=" * 60)
print("LIVE VOLTAGES FROM ADS1115 (TCA9548A Channel 3)")
print("=" * 60)

for ch in range(4):
    cfg = mux_configs[ch]
    bus.write_i2c_block_data(ads, 0x01, [(cfg >> 8) & 0xFF, cfg & 0xFF])
    time.sleep(0.03)
    data = bus.read_i2c_block_data(ads, 0x00, 2)
    raw = (data[0] << 8) | data[1]
    if raw > 32767:
        raw -= 65536
    voltage = (raw * 4.096) / 32768.0
    print(f"  * Pin {channels[ch]:28s}: {voltage:.3f} Volts  (Raw ADC: {raw:5d})")

print("=" * 60)

bus.write_byte(tca, 0x00)
