import paramiko

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect("192.168.137.111", port=22, username="pi", password="pi", timeout=10)
print("[+] SSH Connected successfully as pi@192.168.137.111")

stdin, stdout, stderr = ssh.exec_command("rpicam-hello --list-cameras")
print("\n--- rpicam-hello --list-cameras ---")
print(stdout.read().decode())
print(stderr.read().decode())

stdin, stdout, stderr = ssh.exec_command("dmesg | grep -iE 'imx219|unicam|csi' | tail -n 25")
print("--- DMESG CAMERA LOGS ---")
print(stdout.read().decode())

stdin, stdout, stderr = ssh.exec_command("vcgencmd get_camera")
print("--- VCGENCMD GET_CAMERA ---")
print(stdout.read().decode())

stdin, stdout, stderr = ssh.exec_command("grep -E 'camera|imx219|dtoverlay' /boot/firmware/config.txt")
print("--- /boot/firmware/config.txt ---")
print(stdout.read().decode())

# Test capturing a 1-second still image
print("--- Testing rpicam-still ---")
stdin, stdout, stderr = ssh.exec_command("rpicam-still -t 1000 -o /home/pi/test_capture.jpg")
print("STDOUT:", stdout.read().decode())
print("STDERR:", stderr.read().decode())

stdin, stdout, stderr = ssh.exec_command("ls -lh /home/pi/test_capture.jpg 2>/dev/null")
print("File check:", stdout.read().decode())

ssh.close()
