import subprocess
import threading
import time
import socket
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn

latest_frame = None
frame_lock = threading.Lock()
frame_cond = threading.Condition(frame_lock)

def camera_worker():
    """Continuously stream MJPEG from Raspberry Pi Camera with zero buffer lag."""
    global latest_frame
    while True:
        cmd = [
            "rpicam-vid",
            "-t", "0",
            "-n",
            "--codec", "mjpeg",
            "--width", "800",
            "--height", "600",
            "--framerate", "20",
            "--quality", "75",
            "--flush",
            "-o", "-"
        ]
        try:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
            buf = bytearray()
            while True:
                chunk = p.stdout.read(8192)
                if not chunk:
                    break
                buf.extend(chunk)
                while True:
                    end_idx = buf.find(b"\xff\xd9")
                    if end_idx == -1:
                        break
                    start_idx = buf.find(b"\xff\xd8")
                    if start_idx != -1 and start_idx < end_idx:
                        frame = bytes(buf[start_idx:end_idx + 2])
                        with frame_cond:
                            latest_frame = frame
                            frame_cond.notify_all()
                        buf = buf[end_idx + 2:]
                    else:
                        buf = buf[end_idx + 2:]
            p.terminate()
        except Exception as e:
            time.sleep(1)

class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

class StreamingHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        pass  # Suppress request spam

    def do_GET(self):
        # Enable TCP_NODELAY to disable Nagle's buffering algorithm
        try:
            self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except Exception:
            pass

        if self.path in ["/stream", "/stream.mjpg", "/live", "/api/live-stream"]:
            self.send_response(200)
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.send_header("Expires", "0")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            
            last_frame = None
            while True:
                with frame_cond:
                    # Wait for hardware frame interrupt (max 100ms)
                    frame_cond.wait(timeout=0.1)
                    frame = latest_frame

                if frame and frame is not last_frame:
                    last_frame = frame
                    try:
                        header = (
                            b"--FRAME\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            b"Content-Length: " + str(len(frame)).encode() + b"\r\n\r\n"
                        )
                        self.wfile.write(header + frame + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        break
                    except Exception:
                        break

        elif self.path in ["/frame.jpg", "/snapshot", "/api/stream"]:
            with frame_lock:
                frame = latest_frame
            if frame:
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(frame)))
                self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(frame)
            else:
                self.send_error(503, "Camera warming up")
        else:
            self.send_error(404)

if __name__ == "__main__":
    t = threading.Thread(target=camera_worker, daemon=True)
    t.start()
    print("Zero-lag Camera capture worker started (800x600 @ 20 FPS).")
    
    server = ThreadedHTTPServer(("0.0.0.0", 8080), StreamingHandler)
    print("Ultra-smooth MJPEG Stream Server listening on http://0.0.0.0:8080/stream")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
