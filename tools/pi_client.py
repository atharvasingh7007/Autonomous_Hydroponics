"""Raspberry Pi remote execution and provisioning helper."""
import sys
import paramiko

PI_HOST = "192.168.137.111"
PI_USER = "pi"
PI_PASS = "pi"

def run_ssh(cmd, sudo=False):
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(PI_HOST, port=22, username=PI_USER, password=PI_PASS, timeout=15)
    
    if sudo or "sudo" in cmd:
        # Strip leading sudo if present
        if cmd.startswith("sudo "):
            cmd = cmd[5:]
        cmd = f"echo '{PI_PASS}' | sudo -S {cmd}"
        
    stdin, stdout, stderr = ssh.exec_command(cmd)
    out = stdout.read().decode()
    err = stderr.read().decode()
    ssh.close()
    return out, err

if __name__ == "__main__":
    if len(sys.argv) > 1:
        command = " ".join(sys.argv[1:])
        out, err = run_ssh(command)
        if out:
            print(out, end="")
        if err:
            print("STDERR:", err, file=sys.stderr)
