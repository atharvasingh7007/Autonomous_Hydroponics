"""Raspberry Pi Power Health, Voltage Stability, and GPIO Pin Diagnostics."""
import subprocess
import sys
import re

def check_power_health():
    print("=" * 60)
    print("1. POWER SUPPLY & VOLTAGE HEALTH CHECK")
    print("=" * 60)
    
    # 1. Throttled bitmask
    try:
        res = subprocess.check_output(["vcgencmd", "get_throttled"]).decode().strip()
        val = int(res.split("=")[-1], 16)
        print(f"[+] Throttled Status Code: {res}")
        
        # Bit explanations
        flags = {
            0: "Under-voltage DETECTED RIGHT NOW (< 4.63V)",
            1: "Arm frequency currently capped",
            2: "Currently throttled",
            3: "Soft temperature limit currently active",
            16: "Under-voltage has OCCURRED since boot (power fluctuation detected!)",
            17: "Arm frequency capping has occurred since boot",
            18: "Throttling has occurred since boot",
            19: "Soft temperature limit has occurred since boot"
        }
        
        has_issue = False
        for bit, desc in flags.items():
            if val & (1 << bit):
                print(f"    [!] ALERT (Bit {bit:2d}): {desc}")
                has_issue = True
                
        if not has_issue:
            print("    [+] EXCELLENT: No undervoltage or power dips detected (0x0 = Clean Power).")
    except Exception as e:
        print(f"[-] Could not read throttled status: {e}")

    # 2. Measure internal rail voltages
    rails = ["core", "sdram_c", "sdram_i", "sdram_p"]
    print("\nInternal Rail Voltages:")
    for r in rails:
        try:
            vout = subprocess.check_output(["vcgencmd", "measure_volts", r]).decode().strip()
            print(f"    * {r.upper():8s}: {vout.split('=')[-1]}")
        except Exception:
            pass

    # 3. SoC Temperature
    try:
        tout = subprocess.check_output(["vcgencmd", "measure_temp"]).decode().strip()
        print(f"    * SoC TEMP: {tout.split('=')[-1]}")
    except Exception:
        pass

    # 4. Check dmesg for power events
    print("\nKernel Power Event Log:")
    try:
        dmesg = subprocess.check_output(["dmesg"]).decode()
        events = [line for line in dmesg.split("\n") if re.search(r'undervoltage|voltage|throttl|hwmon', line, re.I)]
        if events:
            for ev in events[-5:]:
                print(f"    [!] {ev}")
        else:
            print("    [+] No undervoltage kernel alerts logged.")
    except Exception as e:
        print(f"[-] Error reading dmesg: {e}")

def check_gpio_pin_states():
    print("\n" + "=" * 60)
    print("2. GPIO PIN LOGIC SCAN (Pins 2 to 27)")
    print("=" * 60)
    
    # Try using pinctrl or raspi-gpio
    tool = None
    for candidate in ["pinctrl", "raspi-gpio"]:
        try:
            subprocess.check_output(["which", candidate])
            tool = candidate
            break
        except Exception:
            pass
            
    if tool == "pinctrl":
        try:
            out = subprocess.check_output(["pinctrl", "get", "2-27"]).decode()
            print(out)
            return
        except Exception:
            pass
    elif tool == "raspi-gpio":
        try:
            out = subprocess.check_output(["raspi-gpio", "get", "2-27"]).decode()
            print(out)
            return
        except Exception:
            pass

    # Fallback to python / sysfs / basic read
    print(f"Checking standard pin assignments:")
    monitored = {
        2: "I2C SDA (Should be HIGH with pull-up)",
        3: "I2C SCL (Should be HIGH with pull-up)",
        4: "1-Wire DS18B20 (Should be HIGH with 4.7k pull-up)",
        14: "UART TX",
        15: "UART RX",
        17: "DHT22",
        18: "Pump 1 (L293D IN1)",
        24: "Pump 2 (L293D IN2)",
        23: "Pump 3 (L293D IN3)",
        25: "Pump 4 (L293D IN4)",
        27: "Relay (Air Pump)",
    }
    for pin, desc in monitored.items():
        print(f"  * GPIO {pin:2d}: {desc}")

if __name__ == "__main__":
    check_power_health()
    check_gpio_pin_states()
