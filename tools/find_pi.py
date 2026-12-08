import socket
import subprocess
import re

print("Pinging raspberrypi and raspberrypi.local...")
for host in ["raspberrypi.local", "raspberrypi", "192.168.137.111"]:
    try:
        ip = socket.gethostbyname(host)
        print(f"[+] Found {host} -> {ip}")
    except Exception as e:
        print(f"[-] Could not resolve {host}")

# Check arp table for Raspberry Pi MAC OUI (2c:cf:67, b8:27:eb, dc:a6:32, e4:5f:01)
p = subprocess.run(["arp", "-a"], capture_output=True, text=True)
print("\nScanning ARP entries for known Raspberry Pi MAC OUIs:")
pi_ouis = ["2c-cf-67", "b8-27-eb", "dc-a6-32", "e4-5f-01", "d8-3a-dd"]
found = False
for line in p.stdout.splitlines():
    for oui in pi_ouis:
        if oui in line.lower():
            print(f"[+] Found Pi in ARP: {line.strip()}")
            found = True
if not found:
    print("[-] No Pi OUI found yet in local ARP cache.")
