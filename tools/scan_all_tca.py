import smbus2 as smbus
import time

bus = smbus.SMBus(1)
tca = 0x70

print("--- Scanning Main Bus 1 (Direct Devices) ---")
direct = []
for addr in range(0x08, 0x78):
    if addr == tca:
        continue
    try:
        bus.write_quick(addr)
        direct.append(f"0x{addr:02X}")
    except Exception:
        pass
print(f"Direct devices on main I2C bus: {direct if direct else 'None'}")

print("\n--- Scanning all 8 Channels of TCA9548A (0 to 7) ---")
for ch in range(8):
    mask = 1 << ch
    try:
        bus.write_byte(tca, mask)
        time.sleep(0.02)
        found = []
        for addr in range(0x08, 0x78):
            if addr == tca:
                continue
            try:
                bus.write_quick(addr)
                found.append(f"0x{addr:02X}")
            except Exception:
                pass
        if found:
            print(f"Channel {ch}: Responding devices -> {found}")
        else:
            print(f"Channel {ch}: Empty")
    except Exception as e:
        print(f"Error switching to Channel {ch}: {e}")

try:
    bus.write_byte(tca, 0x00)
except Exception:
    pass
