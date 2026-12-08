import smbus2 as smbus
import time

bus = smbus.SMBus(1)
tca_addr = 0x70

print("=" * 60)
print(">>> BH1750 LIGHT SENSOR DETECTION & LIVE TEST <<<")
print("=" * 60)

found_location = None

# 1. Scan Main Bus 1 directly
print("\n1. Scanning Direct I2C Bus 1 (GPIO 2/3)...")
for addr in [0x23, 0x5C]:
    try:
        bus.read_byte(addr)
        print(f"   [+] FOUND BH1750 on Direct Bus 1 at address {hex(addr)}!")
        found_location = ("direct", None, addr)
        break
    except Exception:
        pass

# 2. Scan through TCA9548A channels 0 to 7
if not found_location:
    print("\n2. Scanning through TCA9548A Multiplexer Channels (0 to 7)...")
    for ch in range(8):
        mask = 1 << ch
        try:
            bus.write_byte(tca_addr, mask)
            time.sleep(0.01)
            for addr in [0x23, 0x5C]:
                try:
                    bus.read_byte(addr)
                    print(f"   [+] FOUND BH1750 on TCA Channel {ch} at address {hex(addr)}!")
                    found_location = ("tca", ch, addr)
                    break
                except Exception:
                    pass
        except Exception as e:
            print(f"   Error setting TCA channel {ch}: {e}")
        if found_location:
            break

if not found_location:
    print("\n[-] BH1750 not detected at 0x23 or 0x5C on main bus or any TCA channel.")
    print("    Check wiring: VCC -> 3.3V, GND -> GND, SCL -> SCL, SDA -> SDA.")
    # Reset TCA
    try:
        bus.write_byte(tca_addr, 0x00)
    except Exception:
        pass
else:
    mode, ch, dev_addr = found_location
    print("\n3. Reading Live Ambient Light (Lux)...")
    print("   Sampling 5 cycles...")
    print("   " + "-" * 40)
    
    for i in range(5):
        if mode == "tca":
            bus.write_byte(tca_addr, 1 << ch)
            time.sleep(0.01)
            
        # Power ON (0x01)
        bus.write_byte(dev_addr, 0x01)
        time.sleep(0.01)
        # Continuous High-Resolution Mode (0x10)
        bus.write_byte(dev_addr, 0x10)
        time.sleep(0.18) # Measurement time is ~120-180ms
        
        data = bus.read_i2c_block_data(dev_addr, 0x00, 2)
        raw_lux = (data[0] << 8) | data[1]
        lux = raw_lux / 1.2
        
        print(f"   Sample #{i+1}: {lux:.1f} Lux (raw: {raw_lux})")
        time.sleep(0.3)
        
    if mode == "tca":
        bus.write_byte(tca_addr, 0x00)
        
    print("=" * 60)
    print(f"BH1750 STATUS: OPERATIONAL at {hex(dev_addr)} ({'Direct Bus' if mode=='direct' else f'TCA Channel {ch}'})")
    print("=" * 60 + "\n")
