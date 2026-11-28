"""Classic (non-learned) SO-101 controller behind the SAME remote-inference server as ACT/SmolVLA.

The team's traditional pipeline (MayssenThlija/The-agentics: PERCEIVE -> PLAN -> ACT -> VERIFY)
with the missing robot part filled in:
  PERCEIVE  colour/background detection of the box in the fixed overhead camera (scripted/vision.py)
  PLAN      nearest recorded demonstration for that box position (pixel distance), turned towards
            the box with pan(pixel) fitted on all demos            (data/scripted/library.pkl)
  ACT       stream that joint trajectory as action chunks to the robot (lerobot remote inference)
  VERIFY    box gone from the table -> SUCCESS, else retry with the next-nearest demo (MAX_ATTEMPTS)
After a success it looks for the next box, so you can keep putting boxes on the table.

The Mac runs the normal rollout, nothing new to install:   $R rollout scripted "<task>"
Live view + status for the team dashboard:  http://<this PC>:8000/

  make scripted-server        (= python scripts/serve_scripted.py, CPU only)
Env: SPEED (1.0 = demo speed), MAX_ATTEMPTS (2), MAX_PAN_FIX (20 deg), HTTP_PORT (8000), SERVER_PORT (7448)
"""

import json
import logging
import os
import pickle
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import torch
from lerobot.inference import ExecutionMode, FeatureSpec
from lerobot.inference.contracts import ActionChunk, ActionProvenance, PolicyCapabilities
from lerobot.remote_inference import PolicyServer, SessionWorker
from lerobot.transport import ZenohConfig, ZenohTransport
from lerobot.utils import init_logging

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "scripted"))
import vision  # noqa: E402
from build_library import poly  # noqa: E402

log = logging.getLogger("scripted")
JOINTS = ("shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos")
SEM = "so101-degrees-gripper-percent-v1"
FPS = 30.0
N = int(os.environ.get("CHUNK", 20))
SPEED = float(os.environ.get("SPEED", 1.0))
MAX_ATTEMPTS = int(os.environ.get("MAX_ATTEMPTS", 2))
MAX_PAN_FIX = float(os.environ.get("MAX_PAN_FIX", 20))
LIB = Path(os.environ.get("LIBRARY", "/data/scripted/library.pkl"))
CAMS = ("front", "wrist")


def smooth(n):
    x = np.linspace(0, 1, n)
    return x * x * (3 - 2 * x)


class ScriptedRunner:
    def __init__(self, lib):
        self.lib = lib
        box_area = float(np.median([0.8 * d["bbox"][2] * d["bbox"][3] for d in lib["episodes"]]))
        self.scene = vision.Scene(lib["bg"], lib["roi"], lib.get("ref"), box_area)
        self.coef = lib["pan_coef"]
        self.lo, self.hi = lib["lo"] - 3, lib["hi"] + 3
        img = lambda c: FeatureSpec(f"observation.images.{c}", (480, 640, 3), "uint8", "rgb", (), f"rgb-{c}-v1")
        self.capabilities = PolicyCapabilities(
            modes=(ExecutionMode.CHUNK,), prediction_steps=N, execution_steps=N, action_interval=1 / FPS,
            features=(FeatureSpec("observation.state", (6,), "float32", "tensor", JOINTS, SEM),
                      *(img(c) for c in CAMS)),
            action_feature=FeatureSpec("action", (6,), "float32", "tensor", JOINTS, SEM))
        self.lock = threading.Lock()
        self.frame, self.frame_t, self.cam = None, 0.0, None
        self.history = []
        self.successes = self.failures = 0
        self.reset()

    # ---------------------------------------------------------------- state machine
    def reset(self, *, full=True):
        with self.lock:
            self.phase, self.plan, self.hold, self.task = "look", None, None, None
            self.seen, self.tried, self.attempt = [], set(), 0
            self.pick_px, self.demo, self.pan_fix, self.t0 = None, None, 0.0, 0.0
            self.msg = "waiting for /start" if full else "paused"

    def _event(self, text):
        self.msg = text
        self.history = ([time.strftime("%H:%M:%S ") + text] + self.history)[:12]
        log.info(text)

    def _pan(self, px):
        return float(poly(px[0], px[1]) @ self.coef)

    def _make_plan(self, det, task, q):
        colour, kind = vision.colour_of(task), vision.kind_of(task)
        eps = self.lib["episodes"]
        cands = ([d for d in eps if d["colour"] == colour and d["kind"] == kind]
                 or [d for d in eps if d["colour"] == colour] or eps)
        fresh = [d for d in cands if id(d) not in self.tried] or cands
        px = np.array(det["center_px"], float)
        d = min(fresh, key=lambda e: np.hypot(*(np.array(e["px"]) - px)))
        self.tried.add(id(d))
        a = d["actions"].copy()
        moving = np.where(np.abs(a - a[0]).max(1) > 1.5)[0]
        t_start = max(0, int(moving[0]) - 3) if len(moving) else 0
        tc = d["t_close"]
        fix = float(np.clip(self._pan(px) - self._pan(d["px"]), -MAX_PAN_FIX, MAX_PAN_FIX))
        t = np.arange(len(a))
        # turn towards the actual box until it is grasped and lifted, then follow the demo to the carton
        w = np.interp(t, [t_start, t_start + 20, tc + 10, tc + 45], [0, 1, 1, 0])
        a[:, 0] += w * fix
        a = a[t_start:]
        still = np.where(np.abs(np.diff(a, axis=0)).max(1) > 0.3)[0]
        if len(still):
            a = a[: int(still[-1]) + 15]
        if SPEED != 1.0:
            src = np.arange(len(a))
            dst = np.arange(0, len(a) - 1, SPEED)
            a = np.stack([np.interp(dst, src, a[:, j]) for j in range(6)], 1)
        # glide from where the arm is now to the demo's first pose (max ~40 deg/s)
        n_in = int(np.clip(np.abs(a[0, :5] - q[:5]).max() / 40 * FPS, 8, 75))
        lead = q[None] + (a[0] - q)[None] * smooth(n_in)[:, None]
        plan = np.clip(np.vstack([lead, a, np.repeat(a[-1:], 10, 0)]), self.lo, self.hi).astype(np.float32)
        self.plan, self.t0, self.pick_px, self.pan_fix = plan, time.monotonic(), det["center_px"], fix
        self.demo = f"{Path(d['root']).name}#{d['episode']} (box was {np.hypot(*(np.array(d['px']) - px)):.0f}px away)"
        self.attempt += 1
        self.phase = "act"
        self._event(f"ACT attempt {self.attempt}/{MAX_ATTEMPTS}: {colour} box at {det['center_px']}, "
                    f"demo {self.demo}, pan fix {fix:+.1f} deg, {len(plan) / FPS:.1f}s")

    def _hold(self):
        return np.repeat(self.hold[None], N, 0)

    def _step(self, q, rgb, task, now):
        if task != self.task:                     # new instruction (/subtask) -> start over
            if self.task is not None:
                self._event(f"new task: {task}")
            self.task, self.phase, self.plan, self.tried, self.attempt, self.seen = task, "look", None, set(), 0, []
        if self.hold is None:
            self.hold = q.copy()
        colour = vision.colour_of(task)
        if self.phase == "act":
            s = int(round((now - self.t0) * FPS)) + 1
            if s < len(self.plan):
                seg = self.plan[s: s + N]
                return np.vstack([seg, np.repeat(self.plan[-1:], N - len(seg), 0)])
            self.hold, self.phase, self.t_verify = self.plan[-1].copy(), "verify", now
            self.msg = "VERIFY: looking at the table"
        if self.phase == "verify":
            if now - self.t_verify < 1.0:
                return self._hold()
            det = self.scene.find(colour, rgb)
            moved = det is None or np.hypot(*(np.array(det["center_px"]) - self.pick_px)) > 40
            ok = det is None if vision.kind_of(task) == "carton" else (
                self.scene.in_zone(det) if vision.kind_of(task) == "zone" else moved)
            if ok:
                self.successes += 1
                self._event(f"VERIFY: SUCCESS ({colour} box gone from the table) - put the next box down")
                self.phase, self.tried, self.attempt, self.seen = "look", set(), 0, []
                self.t_look = now + 2.0
            elif self.attempt < MAX_ATTEMPTS and det is not None:
                self._event(f"VERIFY: FAILURE, box still at {det['center_px']} - retry with the next-nearest demo")
                self._make_plan(det, task, self.hold)
                return self._step(q, rgb, task, now)
            else:
                self.failures += 1
                self._event(f"VERIFY: FAILURE after {self.attempt} attempts - /reset or a new /subtask to try again")
                self.phase = "done"
            return self._hold()
        if self.phase == "done":
            return self._hold()
        # look: plan once the box was seen at the same place in 2 consecutive frames
        if now < getattr(self, "t_look", 0):
            return self._hold()
        det = self.scene.find(colour, rgb)
        if det is None:
            self.seen = []
            self.msg = f"PERCEIVE: no {colour} box on the table"
            return self._hold()
        self.seen = (self.seen + [det["center_px"]])[-2:]
        if len(self.seen) == 2 and np.hypot(*np.subtract(*self.seen)) < 15:
            self._make_plan(det, task, self.hold)
            return self._step(q, rgb, task, now)
        self.msg = f"PERCEIVE: {colour} box at {det['center_px']}"
        return self._hold()

    # ---------------------------------------------------------------- runner interface
    def predict(self, observation, *, mode=ExecutionMode.CHUNK, inference_delay=0, model_continuation=None,
                canonical_continuation=None, provenance=None):
        started = time.perf_counter()
        f = observation.features
        q = np.asarray(f["observation.state"], np.float32)
        imgs = {c: np.asarray(f[f"observation.images.{c}"]) for c in CAMS}
        cam = min(imgs, key=lambda c: self.scene.match(imgs[c]))    # the camera that looks like the overhead
        now = time.monotonic()
        with self.lock:
            self.frame, self.frame_t, self.cam, self.q = imgs[cam], now, cam, q
            acts = self._step(q, imgs[cam], observation.task, now)
        canon = torch.from_numpy(np.ascontiguousarray(acts, np.float32))
        return ActionChunk(
            model_actions=None, canonical_actions=canon,
            provenance=provenance or ActionProvenance(
                capture_time=observation.capture_time, task=observation.task,
                task_version=observation.task_version, observation_id=observation.observation_id),
            execution_steps=len(canon), server_durations={"policy": time.perf_counter() - started})

    def query(self, observation, *, kind, text):
        raise ValueError("The scripted controller has no text head.")

    def status(self):
        with self.lock:
            return {"phase": self.phase, "message": self.msg, "task": self.task, "attempt": self.attempt,
                    "max_attempts": MAX_ATTEMPTS, "demo": self.demo, "pan_fix_deg": round(self.pan_fix, 1),
                    "camera": self.cam, "camera_match": round(self.scene.match(self.frame), 1) if self.frame is not None else None,
                    "frame_age_s": round(time.monotonic() - self.frame_t, 2) if self.frame is not None else None,
                    "successes": self.successes, "failures": self.failures, "history": self.history,
                    "library_demos": len(self.lib["episodes"]),
                    "table_lab": [round(float(v), 1) for v in self.scene.last_table] if self.scene.last_table is not None else None,
                    "box_ref_lab": self.lib.get("ref")}


# -------------------------------------------------------------------- HTTP: team dashboard API
PANEL = """<div id="scr" style="position:fixed;right:12px;bottom:12px;max-width:440px;background:#111c;color:#eee;
font:13px/1.4 system-ui;padding:10px 12px;border-radius:10px;z-index:9;white-space:pre-wrap"></div>
<script>async function scr(){try{const s=await (await fetch(base+'/status')).json();
document.getElementById('scr').textContent=`SCRIPTED CONTROLLER  ${s.phase.toUpperCase()}  attempt ${s.attempt}/${s.max_attempts}
${s.message}
task: ${s.task||'-'}   camera: ${s.camera||'-'} (match ${s.camera_match})
demo: ${s.demo||'-'}   pan fix ${s.pan_fix_deg} deg
success ${s.successes}   failure ${s.failures}
`+s.history.slice(0,5).join('\\n')}catch(e){}}setInterval(scr,500);scr();</script>"""


def http_server(runner, port):
    dashboard = HERE / "dashboard" / "index.html"

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, indent=1).encode(), "application/json")

        def _objects(self, frame):
            objs = runner.scene.objects(frame)
            for o in objs:
                o.update(zone="drop" if runner.scene.in_zone(o) else "table", height_mm=None, seen="1/1")
            return objs

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            with runner.lock:
                frame, age = runner.frame, time.monotonic() - runner.frame_t
            if u.path == "/":
                self.send_response(302)
                self.send_header("Location", f"/dashboard?server=http://{self.headers.get('Host', 'localhost')}")
                return self.end_headers()
            if u.path == "/dashboard":
                html = dashboard.read_text() if dashboard.is_file() else "<html><body><script>let base='';</script></body></html>"
                return self._send(200, html.replace("</body>", PANEL + "</body>").encode(), "text/html; charset=utf-8")
            if u.path == "/status":
                return self._json(runner.status())
            if u.path == "/health":
                return self._json({"camera_ok": frame is not None and age < 3, "background": True,
                                   "drop_zone_found": runner.scene.zone is not None or True,
                                   "frame_age_s": round(age, 2) if frame is not None else None,
                                   "controller": runner.status()["phase"]})
            if frame is None and u.path in ("/objects", "/check_drop", "/image.jpg", "/raw.jpg"):
                if u.path not in ("/image.jpg", "/raw.jpg"):
                    return self._json({"objects": [], "in_drop": False, "count": 0})
                frame = runner.lib["bg"]
            if u.path == "/objects":
                objs = [o for o in self._objects(frame)
                        if (not q.get("label") or o["label"] == q["label"])
                        and (not q.get("color") or o["color"] == q["color"])
                        and (not q.get("zone") or o["zone"] == q["zone"])]
                return self._json({"time": time.time(), "objects": objs})
            if u.path == "/check_drop":
                objs = [o for o in self._objects(frame) if o["zone"] == "drop"
                        and (not q.get("label") or o["label"] == q["label"])]
                return self._json({"in_drop": bool(objs), "count": len(objs), "objects": objs})
            if u.path == "/raw.jpg":
                return self._send(200, cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                                                    [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes(), "image/jpeg")
            if u.path == "/image.jpg":
                st = runner.status()
                marks = [(runner.pick_px, (0, 255, 0))] if runner.pick_px is not None else []
                img = vision.annotate(frame, self._objects(frame), runner.scene.zone,
                                      [f"{st['phase'].upper()}  attempt {st['attempt']}/{MAX_ATTEMPTS}",
                                       st["message"][:70]], roi=runner.scene.roi, marks=marks)
                return self._send(200, cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes(), "image/jpeg")
            self._json({"error": "unknown path", "endpoints": ["/", "/dashboard", "/status", "/health",
                                                                "/objects", "/check_drop", "/image.jpg"]}, 404)

    srv = ThreadingHTTPServer(("0.0.0.0", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True, name="http").start()
    return srv


def main():
    init_logging()
    if not LIB.is_file():
        sys.exit(f"!! {LIB} missing: run  python scripts/scripted/build_library.py /data/new30/so101_boxes")
    with open(LIB, "rb") as f:
        lib = pickle.load(f)
    runner = ScriptedRunner(lib)
    port, http_port = os.environ.get("SERVER_PORT", "7448"), int(os.environ.get("HTTP_PORT", 8000))
    http_server(runner, http_port)
    worker = SessionWorker(runner, deployment="so101", artifact_identity=f"scripted:{LIB.stat().st_mtime_ns}",
                           semantics=SEM, action_deadline_s=10.0, idle_timeout_s=10.0)
    server = PolicyServer(worker, ZenohTransport(ZenohConfig(mode="peer", listen_endpoints=[f"tcp/0.0.0.0:{port}"])))
    tasks = sorted({d["task"] for d in lib["episodes"]})
    print(f">> scripted controller: {len(lib['episodes'])} demos, overhead camera '{lib['cam']}', tasks {tasks}")
    print(f">> dashboard: http://<this PC>:{http_port}/        policy server: tcp/0.0.0.0:{port}")
    print(f'>> on the Mac:  $R rollout scripted "{tasks[0]}"   then type /start')
    sys.stdout.flush()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda s, _: server.stop(reason=signal.Signals(s).name))
    server.serve()


if __name__ == "__main__":
    main()
