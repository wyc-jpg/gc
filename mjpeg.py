# -*- coding: utf-8 -*-
"""
mjpeg.py —— 用标准库起一个 MJPEG 网页，局域网内浏览器可看实时画面

为什么需要：
    板子通过 ssh（VS Code Remote）连，没有 X 服务器，cv2.imshow 必崩。
    把每帧压成 jpg 放进一个共享槽，再用 http.server 以 multipart 推给浏览器，
    在 Windows 上打开 http://<板子IP>:8080 就能看到实时画面——不必装任何东西，
    也不必配 X11 转发。

用法：
    from mjpeg import push, start
    start(8080)          # 起服务（端口被占会自动换）
    ...
    push(vis)            # 每帧调一次即可
"""

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

_latest = {"jpeg": b"", "count": 0}
_lock = threading.Lock()
_started = False


def push(img, quality=80):
    """把一帧放进共享槽。"""
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:
        with _lock:
            _latest["jpeg"] = buf.tobytes()
            _latest["count"] += 1


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):        # 不刷屏
        pass

    def do_GET(self):
        if self.path.startswith("/snap"):
            with _lock:
                j = _latest["jpeg"]
            if not j:
                self.send_error(503, "no frame yet")
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(j)))
            self.end_headers()
            self.wfile.write(j)
            return

        if self.path != "/":
            self.send_error(404)
            return

        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while True:
                with _lock:
                    j = _latest["jpeg"]
                if not j:
                    time.sleep(0.05)
                    continue
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                self.wfile.write(b"Content-Length: " + str(len(j)).encode() + b"\r\n\r\n")
                self.wfile.write(j + b"\r\n")
                time.sleep(0.04)
        except Exception:
            return


def start(port=8080, tries=10):
    """起服务，返回实际端口；失败返回 None（不影响主程序）。"""
    global _started
    if _started:
        return port
    for p in range(port, port + tries):
        try:
            srv = ThreadingHTTPServer(("0.0.0.0", p), _Handler)
        except OSError:
            continue
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        _started = True
        print(f"实时画面：在 Windows 浏览器打开  http://<板子IP>:{p}/   （单张截图 /snap）")
        return p
    print("端口都被占用，未能起网页服务；程序照常运行（画面仍存 _headless.jpg）")
    return None
