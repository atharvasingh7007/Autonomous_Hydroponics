import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('192.168.137.111', port=22, username='pi', password='pi', timeout=15)

sftp = ssh.open_sftp()
with sftp.open('/boot/firmware/config.txt', 'r') as f:
    text = f.read().decode('utf-8')

# Fix camera config
text = text.replace('camera_auto_detect=0', 'camera_auto_detect=1')
if 'dtoverlay=imx219' in text and not '#dtoverlay=imx219' in text:
    text = text.replace('dtoverlay=imx219', '#dtoverlay=imx219')

with open('temp_config.txt', 'w') as f:
    f.write(text)

sftp.put('temp_config.txt', '/home/pi/new_config.txt')
sftp.close()

stdin, stdout, stderr = ssh.exec_command("echo 'pi' | sudo -S cp /home/pi/new_config.txt /boot/firmware/config.txt")
out = stdout.read().decode()
err = stderr.read().decode()
print("Copied new config.txt:", out, err)

stdin, stdout, stderr = ssh.exec_command("grep -n -E 'camera_auto_detect|imx219' /boot/firmware/config.txt")
print("Verification:\n", stdout.read().decode())

print("Rebooting Pi to apply hardware changes...")
ssh.exec_command("echo 'pi' | sudo -S reboot")
ssh.close()
print("Reboot signal sent successfully.")
