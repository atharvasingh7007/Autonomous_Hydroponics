import paramiko

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('192.168.137.111', port=22, username='pi', password='pi', timeout=8)

for cmd in ['which rpicam-vid', 'rpicam-vid --help', 'python3 -c "import picamera2; print(\'PICAMERA2_OK\')"']:
    stdin, stdout, stderr = ssh.exec_command(cmd)
    out = stdout.read().decode()
    err = stderr.read().decode()
    print(f"=== {cmd} ===")
    print(out[:200] if len(out) > 200 else out)
    if err: print("ERR:", err[:100])

ssh.close()
