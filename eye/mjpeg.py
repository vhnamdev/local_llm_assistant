"""Loopback-only MJPEG view of annotated Eye frames; reach it through an SSH tunnel."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

import cv2

PAGE = b'<!doctype html><title>NIMO Eye</title><body style="margin:0;background:#111">' \
       b'<img src="/stream" style="width:100%;max-width:960px;display:block;margin:auto"></body>'


class MjpegServer:
    def __init__(self, port, host='127.0.0.1'):
        self.jpeg = None; self.sequence = 0; self.closed = False
        self.condition = threading.Condition()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args): pass

            def do_GET(self):
                if self.path == '/':
                    self.send_response(200); self.send_header('Content-Type', 'text/html')
                    self.send_header('Content-Length', str(len(PAGE))); self.end_headers(); self.wfile.write(PAGE)
                    return
                if self.path != '/stream':
                    self.send_error(404); return
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-store'); self.end_headers()
                seen = -1
                try:
                    while True:
                        with owner.condition:
                            owner.condition.wait_for(lambda: owner.closed or owner.sequence != seen, timeout=2)
                            if owner.closed: return
                            if owner.sequence == seen: continue
                            seen, jpeg = owner.sequence, owner.jpeg
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                                         + str(len(jpeg)).encode() + b'\r\n\r\n' + jpeg + b'\r\n')
                except (BrokenPipeError, ConnectionResetError):
                    pass  # viewer closed the page

        self.server = ThreadingHTTPServer((host, port), Handler); self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={'poll_interval': .2}, daemon=True)
        self.thread.start()

    def publish(self, frame):
        ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not ok: raise ValueError('JPEG encoding failed')
        with self.condition:
            self.jpeg = encoded.tobytes(); self.sequence += 1; self.condition.notify_all()

    def close(self):
        with self.condition:
            self.closed = True; self.condition.notify_all()
        self.server.shutdown(); self.server.server_close()
