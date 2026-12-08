import paramiko
import time
import os

print("Waiting for Raspberry Pi to boot up...")
ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())

connected = False
for attempt in range(20):
    try:
        ssh.connect("192.168.137.111", port=22, username="pi", password="pi", timeout=3)
        connected = True
        print(f"Connected on attempt #{attempt+1}!")
        break
    except Exception:
        time.sleep(2)

if not connected:
    print("Failed to reconnect to Pi within 40 seconds.")
    exit(1)

# Check detected cameras
stdin, stdout, stderr = ssh.exec_command("rpicam-hello --list-cameras")
cam_list = stdout.read().decode()
cam_err = stderr.read().decode()
print("Camera Detection Output:\n", cam_list, cam_err)

stdin, stdout, stderr = ssh.exec_command("dmesg | grep -iE 'imx219|unicam|csi' | tail -n 15")
print("Recent Camera DMESG:\n", stdout.read().decode())

# If camera detected, capture a test frame
if "imx219" in cam_list.lower() or "available" in cam_list.lower() and "no cameras" not in cam_list.lower():
    print("Camera detected! Capturing plant image...")
    stdin, stdout, stderr = ssh.exec_command("rpicam-still -t 1500 --width 640 --height 480 -o /home/pi/plant_photo.jpg")
    print("Capture output:\n", stdout.read().decode(), stderr.read().decode())
    
    # Download the image to local hydro-ml/data/
    os.makedirs("hydro-ml/data/captured", exist_ok=True)
    sftp = ssh.open_sftp()
    local_path = "hydro-ml/data/captured/plant_photo.jpg"
    sftp.get("/home/pi/plant_photo.jpg", local_path)
    sftp.close()
    print(f"Image successfully downloaded to {local_path}!")

ssh.close()
