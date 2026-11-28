"""Perception server: runs the OAK camera + detector and answers questions over HTTP.

Teammates (imitation learning / LLM) call it from their own computer on the same Wi-Fi:
    GET  /health                      camera + background status
    GET  /objects                     all objects  (filters: ?label=orange_box&color=black&zone=drop&frames=5)
    GET  /check_drop                  is something in the drop zone? (filters: ?label=...&color=...)
    GET  /image.jpg                   current annotated camera image (open in a browser)
    POST /background                  capture a new background (table must be EMPTY, arm parked)

Run:   python perception_server.py            (port 8000, with preview window)
       python perception_server.py --no-show  (no window)
In the preview window: b = capture background, q = quit.
Do NOT run detect_view.py at the same time (only one program can use the camera).
"""
import argparse
import json
import math
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from detect_view import HERE, draw
from detector import Detector
from oak_camera import OakCamera


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.history = deque(maxlen=15)  # detections of the last frames
        self.jpg = None
        self.last_frame_time = 0.0
        self.camera_ok = False
        self.bg_request = False
        self.bg_done = threading.Event()


def stable_objects(history, n):
    """Combine the last n frames: keep objects seen in at least half of them (removes flicker)."""
    frames = list(history)[-n:]
    if not frames:
        return []
    clusters = []
    for objs in frames:
        for o in objs:
            for cl in clusters:
                r = cl[0]
                if r["label"] == o["label"] and r["color"] == o["color"] and \
                        math.dist(r["center_px"], o["center_px"]) < 30:
                    cl.append(o)
                    break
            else:
                clusters.append([o])
    need = math.ceil(len(frames) / 2)
    out = []
    for cl in clusters:
        if len(cl) < need:
            continue
        o = dict(cl[-1])
        o["center_px"] = [int(np.median([c["center_px"][i] for c in cl])) for i in (0, 1)]
        hs = [c["height_mm"] for c in cl if c["height_mm"] is not None]
        o["height_mm"] = int(np.median(hs)) if hs else None
        o["seen"] = f"{min(len(cl), len(frames))}/{len(frames)} frames"
        out.append(o)
    out.sort(key=lambda o: o["center_px"][0])
    return out


def filter_objects(objs, q):
    for key in ("label", "color", "zone"):
        if key in q:
            objs = [o for o in objs if o[key] == q[key]]
    return objs


def make_handler(state, det):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the terminal quiet
            pass

        def _json(self, code, obj):
            body = json.dumps(obj, indent=2).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _objects(self, q):
            n = max(1, min(15, int(q.get("frames", 5))))
            with state.lock:
                hist = list(state.history)
                age = time.time() - state.last_frame_time
            return filter_objects(stable_objects(hist, n), q), age

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path == "/health":
                with state.lock:
                    age = time.time() - state.last_frame_time
                return self._json(200, {
                    "camera_ok": state.camera_ok and age < 3,
                    "last_frame_age_s": round(age, 2),
                    "has_background": det.has_background(),
                    "drop_zone_found": det.drop_zone is not None,
                })
            if u.path in ("/objects", "/check_drop"):
                if not state.camera_ok:
                    return self._json(503, {"error": "camera not connected"})
                objs, age = self._objects(q)
                if u.path == "/objects":
                    return self._json(200, {"time": time.time(), "frame_age_s": round(age, 2),
                                            "count": len(objs), "objects": objs})
                in_drop = [o for o in objs if o["zone"] == "drop"]
                return self._json(200, {"in_drop": bool(in_drop), "count": len(in_drop), "objects": in_drop})
            if u.path == "/image.jpg":
                with state.lock:
                    jpg = state.jpg
                if jpg is None:
                    return self._json(503, {"error": "no image yet"})
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
                return
            self._json(404, {"error": "unknown path", "endpoints": [
                "GET /health", "GET /objects?label=&color=&zone=&frames=", "GET /check_drop?label=&color=",
                "GET /image.jpg", "POST /background"]})

        def do_POST(self):
            if urlparse(self.path).path != "/background":
                return self._json(404, {"error": "unknown path"})
            state.bg_done.clear()
            state.bg_request = True
            ok = state.bg_done.wait(timeout=20)
            self._json(200 if ok else 504, {"ok": ok, "drop_zone_found": det.drop_zone is not None})

    return Handler


def capture_background(cam, det, state):
    print("Capturing background... keep the table empty.")
    colors, depths = [], []
    for _ in range(15):
        c, d = cam.read()
        colors.append(c)
        depths.append(d)
    det.set_background(colors, depths)
    with state.lock:
        state.history.clear()
    print("Background saved. Drop zone:", "found" if det.drop_zone else "NOT found")


def camera_loop(det, state, show):
    """Returns True when the user pressed q."""
    with OakCamera() as cam:
        state.camera_ok = True
        while True:
            color, depth = cam.read()
            if state.bg_request:
                capture_background(cam, det, state)
                state.bg_request = False
                state.bg_done.set()
                continue
            objs = det.detect(color, depth)
            img = draw(color, objs, det.has_background(), det.roi, det.drop_zone)
            jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            with state.lock:
                state.history.append(objs)
                state.jpg = jpg
                state.last_frame_time = time.time()
            if show:
                cv2.imshow("perception server", img)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    return True
                if key == ord("b"):
                    state.bg_request = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-show", action="store_true", help="no preview window")
    args = ap.parse_args()

    det = Detector(HERE)
    state = State()
    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(state, det))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Perception server running on port {args.port}.  Try: http://localhost:{args.port}/objects")

    while True:  # reconnect loop
        try:
            if camera_loop(det, state, not args.no_show):
                break
        except KeyboardInterrupt:
            break
        except Exception as e:
            state.camera_ok = False
            print(time.strftime("%H:%M:%S"), f"Camera lost ({type(e).__name__}). Reconnecting in 3 s...")
            time.sleep(3)
    server.shutdown()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
