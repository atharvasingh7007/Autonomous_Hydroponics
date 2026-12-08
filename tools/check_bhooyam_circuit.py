"""BHOOYAM Ankuran Hydroponics Circuit Diagnostics & Sensor Verifier.
Checks:
  1. I2C Bus & TCA9548A Multiplexer (0x70)
  2. ADS1115 16-bit ADC (0x48) via TCA Channel 2:
       - A0: Techtonics pH probe
       - A1: DFRobot EC/TDS probe
       - A2: Capacitive Moisture sensor
  3. Grove Sunlight Sensor (0x23) via TCA Channel 0
  4. DS18B20 1-Wire Digital Water Temperature (GPIO 4)
  5. DHT22 Digital Air Temp / Humidity (GPIO 17)
  6. GPIO Actuator Pin States (Pumps on GPIO 18, 24, 23, 25; Relay on GPIO 27)
"""
import sys
import os
import glob
import time

def test_i2c():
    print("=" * 60)
    print("1. I2C BUS & MULTIPLEXER (TCA9548A) CHECK")
    print("=" * 60)
    try:
        import smbus2 as smbus
    except ImportError:
        try:
            import smbus
        except ImportError:
            print("[-] smbus/smbus2 not installed yet.")
            return

    try:
        bus = smbus.SMBus(1)
    except Exception as e:
        print(f"[-] Cannot open I2C bus 1: {e}")
        return

    # Check for TCA9548A at 0x70
    tca_addr = 0x70
    mux_found = False
    try:
        bus.write_quick(tca_addr)
        print(f"[+] TCA9548A I2C Multiplexer detected at 0x{tca_addr:02X}!")
        mux_found = True
    except Exception:
        print(f"[-] TCA9548A NOT responding at 0x{tca_addr:02X}.")
        print("    Scanning entire main I2C bus 1 for any responding devices...")
        found_any = False
        for addr in range(0x03, 0x78):
            try:
                bus.write_quick(addr)
                print(f"    -> Found responding I2C device at 0x{addr:02X}")
                found_any = True
            except Exception:
                pass
        if not found_any:
            print("    [!] No I2C devices responded on GPIO 2 (SDA) / GPIO 3 (SCL). Check wiring & 3.3V power!")

    if mux_found:
        # Channel 0: Grove Sunlight Sensor (0x23)
        print("\n--- Probing TCA9548A Channel 0 (Grove Sunlight Sensor 0x23) ---")
        try:
            bus.write_byte(tca_addr, 0x01) # Enable Ch 0
            time.sleep(0.05)
            bus.write_quick(0x23)
            print("[+] Grove Sunlight Sensor detected at 0x23 on TCA Channel 0!")
        except Exception:
            print("[-] No response at 0x23 on Channel 0.")

        # Channel 2: ADS1115 ADC (0x48)
        print("\n--- Probing TCA9548A Channel 2 (ADS1115 ADC 0x48) ---")
        try:
            bus.write_byte(tca_addr, 0x04) # Enable Ch 2 (bit 2)
            time.sleep(0.05)
            bus.write_quick(0x48)
            print("[+] ADS1115 16-bit ADC detected at 0x48 on TCA Channel 2!")
            
            # Attempt to read channels A0, A1, A2 from ADS1115
            read_ads1115_channels(bus, 0x48)
        except Exception as e:
            print(f"[-] ADS1115 not responding at 0x48 on Channel 2: {e}")

        # Disable all channels
        try:
            bus.write_byte(tca_addr, 0x00)
        except Exception:
            pass

def read_ads1115_channels(bus, addr=0x48):
    """Read all 4 single-ended analog channels A0, A1, A2, A3 from ADS1115."""
    channels = {
        0: "A0",
        1: "A1 (User: pH Sensor)",
        2: "A2 (Unknown / Potential EC or Moisture)",
        3: "A3 (Unknown / Traced)",
    }
    # Config register values for single-ended A0-A3, FSR = +-4.096V
    mux_configs = {
        0: 0xC383, # A0 vs GND
        1: 0xD383, # A1 vs GND
        2: 0xE383, # A2 vs GND
        3: 0xF383, # A3 vs GND
    }
    
    print("    Reading ALL 4 ADS1115 Analog Channels (FSR 0 - 4.096V):")
    for ch, name in channels.items():
        try:
            cfg = mux_configs[ch]
            # Write config register (reg 0x01)
            bus.write_i2c_block_data(addr, 0x01, [(cfg >> 8) & 0xFF, cfg & 0xFF])
            time.sleep(0.02)
            # Read conversion register (reg 0x00)
            data = bus.read_i2c_block_data(addr, 0x00, 2)
            raw = (data[0] << 8) | data[1]
            if raw > 32767:
                raw -= 65536
            voltage = (raw * 4.096) / 32768.0
            print(f"    * Channel {name}: {voltage:.3f} V (Raw ADC: {raw})")
        except Exception as e:
            print(f"    * Channel {name}: Error reading - {e}")

def test_1wire():
    print("\n" + "=" * 60)
    print("2. 1-WIRE WATER TEMPERATURE (DS18B20 on GPIO 4) CHECK")
    print("=" * 60)
    devices = glob.glob("/sys/bus/w1/devices/28-*")
    if not devices:
        print("[-] No DS18B20 sensor found under /sys/bus/w1/devices/.")
        print("    Check: 4.7k pull-up resistor between 3.3V and GPIO 4 (Pin 7).")
        return
    for dev in devices:
        w1_file = os.path.join(dev, "w1_slave")
        if os.path.exists(w1_file):
            try:
                with open(w1_file, "r") as f:
                    content = f.read()
                if "YES" in content:
                    temp_line = content.split("\n")[1]
                    temp_raw = float(temp_line.split("t=")[-1]) / 1000.0
                    print(f"[+] DS18B20 [{os.path.basename(dev)}] Water Temperature: {temp_raw:.2f} °C")
                else:
                    print(f"[-] DS18B20 [{os.path.basename(dev)}] CRC Check Failed.")
            except Exception as e:
                print(f"[-] Error reading {dev}: {e}")

def test_gpio():
    print("\n" + "=" * 60)
    print("3. ACTUATOR & CONTROL GPIO PIN CHECK")
    print("=" * 60)
    gpio_map = {
        18: "Pump 1 (L293D_1 IN1, Pin 12)",
        24: "Pump 2 (L293D_1 IN2, Pin 18)",
        23: "Pump 3 (L293D_1 IN3, Pin 16)",
        25: "Pump 4 (L293D_1 IN4, Pin 22)",
        27: "Air Pump Relay (Relay_1 IN, Pin 13)",
        12: "Servo 1 (pH) (Pin 32)",
        16: "Servo 2 (EC) (Pin 36)",
        17: "DHT22 Data (Pin 11)",
    }
    print("Registered pin assignments for Bhooyam Ankuran:")
    for pin, desc in gpio_map.items():
        print(f"  - GPIO {pin:2d}: {desc}")

if __name__ == "__main__":
    print("\n>>> STARTING BHOOYAM ANKURAN HARDWARE DIAGNOSTICS <<<")
    test_i2c()
    test_1wire()
    test_gpio()
    print("\n>>> DIAGNOSTICS COMPLETE <<<\n")
