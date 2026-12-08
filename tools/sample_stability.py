import smbus2 as smbus
import time

bus = smbus.SMBus(1)
tca = 0x70
ads = 0x48

bus.write_byte(tca, 0x08)
time.sleep(0.02)

mux_configs = [0xC383, 0xD383, 0xE383, 0xF383]

print("Sample |    A0 (V)   |  A1: pH (V) |  A2: EC? (V)|   A3 (V)    ")
print("-" * 62)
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
    print(f"  #{i+1:2d}   |   {volts[0]:.3f} V   |   {volts[1]:.3f} V   |   {volts[2]:.3f} V   |  {volts[3]:.3f} V  ")
    time.sleep(0.3)

bus.write_byte(tca, 0x00)
