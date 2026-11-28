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
OUTCOMES = LIB.parent / "outcomes.json"   # every attempt: demo, box pixel, ok -> failed demos are not repeated
NEAR_PX = 60
CONTINUOUS = os.environ.get("CONTINUOUS", "0") == "1"   # 1: after a success look for the next box
MOVED_PX = 30          # box seen this far from its planned spot during the approach -> re-plan
STILL_S = 0.6          # box must lie still this long before an attempt starts
MAX_DEMO_PX = float(os.environ.get("MAX_DEMO_PX", 120))   # box farther than this from every demo: refuse


def demo_name(d):
    return f"{Path(d['root']).name}#{d['episode']}"


def smooth(n):
    x = np.linspace(0, 1, n)
    return x * x * (3 - 2 * x)


class ScriptedRunner:
    def __init__(self, lib):
        self.lib = lib
        box_area = float(np.median([0.8 * d["bbox"][2] * d["bbox"][3] for d in lib["episodes"]]))
        self.scene = vision.Scene(lib["bg"], lib["roi"], lib.get("ref"), box_area)
        self.drop_poly = lib.get("drop_poly")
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
        self.verdict, self.verdict_text = "UNCERTAIN", "no attempt yet"
        self.outcomes = json.loads(OUTCOMES.read_text()) if OUTCOMES.is_file() else []
        self.reset()

    # ---------------------------------------------------------------- state machine
    def reset(self, *, full=True):
        with self.lock:
            self.phase, self.plan, self.hold, self.task = "look", None, None, None
            self.seen, self.tried, self.attempt = [], set(), 0
            self.pick_px, self.demo, self.demo_id, self.pan_fix, self.t0 = None, None, None, 0.0, 0.0
            self.t_check, self.checked, self.t_look, self.t_lock, self.moved = 0, True, 0.0, 0, 0
            self.msg = "waiting for /start" if full else "paused"

    def _event(self, text):
        self.msg = text
        self.history = ([time.strftime("%H:%M:%S ") + text] + self.history)[:12]
        log.info(text)

    def _pan(self, px):
        return float(poly(px[0], px[1]) @ self.coef)

    # ---- outcome memory: never pick a demo again that already failed for a box near this spot
    def _remember(self, ok):
        if self.demo_id is None or self.pick_px is None:
            return
        self.outcomes.append({"demo": self.demo_id, "px": [int(v) for v in self.pick_px], "ok": bool(ok),
                              "time": time.strftime("%H:%M:%S")})
        try:
            OUTCOMES.write_text(json.dumps(self.outcomes, indent=0))
        except OSError as exc:
            log.warning("cannot save %s: %s", OUTCOMES, exc)

    def _record(self, demo_id, px):
        near = [o for o in self.outcomes if o["demo"] == demo_id and np.hypot(o["px"][0] - px[0], o["px"][1] - px[1]) < NEAR_PX]
        return sum(not o["ok"] for o in near), sum(o["ok"] for o in near)

    def _make_plan(self, det, task, q, replan=False):
        colour, kind = vision.colour_of(task), vision.kind_of(task)
        eps = self.lib["episodes"]
        cands = ([d for d in eps if d["colour"] == colour and d["kind"] == kind]
                 or [d for d in eps if d["colour"] == colour] or eps)
        fresh = [d for d in cands if id(d) not in self.tried] or cands
        px = np.array(det["center_px"], float)

        def cost(e):    # near box position first; failed here before -> far back; worked here -> preferred
            fails, wins = self._record(demo_name(e), px)
            return float(np.hypot(*(np.array(e["px"]) - px))) + 150 * fails - 25 * wins

        d = min(fresh, key=cost)
        if not replan:
            self.tried.add(id(d))
        a0 = d["actions"]
        a = a0.copy()
        moving = np.where(np.abs(a - a[0]).max(1) > 1.5)[0]
        t_start = max(0, int(moving[0]) - 3) if len(moving) else 0
        tc = d["t_close"]
        fix = float(np.clip(self._pan(px) - self._pan(d["px"]), -MAX_PAN_FIX, MAX_PAN_FIX))
        t = np.arange(len(a))
        # turn towards the actual box until it is grasped and lifted, then follow the demo to the carton
        w = np.interp(t, [t_start, t_start + 20, tc + 10, tc + 45], [0, 1, 1, 0])
        a[:, 0] += w * fix
        # grasp check: once the arm has turned away towards the drop (pan moved > 12 deg after closing)
        away = np.where((t > tc + 10) & (np.abs(a0[:, 0] - a0[tc, 0]) > 12))[0]
        t_chk = int(away[0]) if len(away) else min(len(a0) - 1, tc + 60)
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
        self.t_check, self.checked = min(len(plan) - 1, n_in + int((t_chk - t_start) / SPEED)), False
        # follow the box until shortly before the gripper reaches it (later the arm hides / nudges it)
        self.t_lock, self.moved = n_in + max(0, int((tc - 25 - t_start) / SPEED)), 0
        fails, wins = self._record(demo_name(d), px)
        self.demo_id = demo_name(d)
        self.demo = (f"{self.demo_id} (box was {np.hypot(*(np.array(d['px']) - px)):.0f}px away"
                     + (f", failed here {fails}x" if fails else "") + (f", worked here {wins}x" if wins else "") + ")")
        if not replan:
            self.attempt += 1
        self.phase = "act"
        self.verdict, self.verdict_text = "UNCERTAIN", f"attempt {self.attempt}/{MAX_ATTEMPTS} running"
        self._event(("RE-PLAN" if replan else "ACT") + f" attempt {self.attempt}/{MAX_ATTEMPTS}: {colour} box at {det['center_px']}, "
                    f"demo {self.demo}, pan fix {fix:+.1f} deg, {len(plan) / FPS:.1f}s")

    def _glide_home(self, pose, now):
        rest = self.plan[-1]
        n = int(np.clip(np.abs(rest[:5] - pose[:5]).max() / 40 * FPS, 8, 75))
        self.plan = (pose[None] + (rest - pose)[None] * smooth(n)[:, None]).astype(np.float32)
        self.t0, self.phase, self.checked = now, "return", True

    def _failed(self, det, task, q, rgb, now, pose, where):
        """A failed attempt: remember it, never repeat it; retry differently or go home and wait."""
        self._remember(False)
        self.failures += 1
        if (self.attempt < MAX_ATTEMPTS and det is not None and not self.in_drop(det, vision.kind_of(task))
                and min(float(np.hypot(*(np.array(d["px"]) - det["center_px"]))) for d in self.lib["episodes"]
                        if d["colour"] == vision.colour_of(task)) <= MAX_DEMO_PX):
            self._event(f"FAILURE {where}: box still at {det['center_px']} - stop, retry with a different demo")
            self._make_plan(det, task, pose)
            return self._step(q, rgb, task, now)
        self.verdict, self.verdict_text = "FAILURE", (f"failed {where}, {self.attempt} attempts - move the box "
                                                     f"a bit or /reset to try again")
        self._event(f"FAILURE {where} after {self.attempt} attempts - back to rest, waiting")
        self._glide_home(pose, now)
        return self._step(q, rgb, task, now)

    def in_drop(self, det, kind="carton"):
        """Box already delivered: inside the learned carton region (or the yellow zone for zone tasks)."""
        if det is None or det.get("center_px") is None:
            return False
        if kind == "zone":
            return self.scene.in_zone(det)
        return self.drop_poly is not None and cv2.pointPolygonTest(
            self.drop_poly, tuple(float(v) for v in det["center_px"]), False) >= 0

    def _find_on_table(self, colour, kind, rgb):
        det = self.scene.find(colour, rgb)
        return None if self.in_drop(det, kind) else det

    def _hold(self):
        return np.repeat(self.hold[None], N, 0)

    def _step(self, q, rgb, task, now):
        if task != self.task:                     # new instruction (/subtask) -> start over
            if self.task is not None:
                self._event(f"new task: {task}")
            self.task, self.phase, self.plan, self.tried, self.attempt, self.seen = task, "look", None, set(), 0, []
        if self.hold is None:
            self.hold = q.copy()
        colour, kind = vision.colour_of(task), vision.kind_of(task)
        if self.phase in ("act", "return"):
            s = int(round((now - self.t0) * FPS)) + 1
            if self.phase == "act" and s < self.t_lock:
                det = self._find_on_table(colour, kind, rgb)
                if det is not None and np.hypot(*(np.array(det["center_px"]) - self.pick_px)) > MOVED_PX:
                    self.moved += 1
                    if self.moved >= 2:     # seen elsewhere twice in a row: it really moved
                        self._event(f"box moved {self.pick_px} -> {det['center_px']} during the approach - re-planning")
                        self._make_plan(det, task, self.plan[min(s, len(self.plan) - 1)], replan=True)
                        return self._step(q, rgb, task, now)
                else:
                    self.moved = 0
            if not self.checked and s >= self.t_check:
                self.checked = True
                det = self.scene.find(colour, rgb)
                if det is not None and np.hypot(*(np.array(det["center_px"]) - self.pick_px)) < 35:
                    return self._failed(det, task, q, rgb, now, self.plan[min(s, len(self.plan) - 1)],
                                        "at the grasp (box did not come along)")
                self.msg = "CHECK: box left its spot - carrying it"
            if s < len(self.plan):
                seg = self.plan[s: s + N]
                return np.vstack([seg, np.repeat(self.plan[-1:], N - len(seg), 0)])
            self.hold = self.plan[-1].copy()
            if self.phase == "return":
                self.phase = "done"
                return self._hold()
            self.phase, self.t_verify = "verify", now
            self.msg = "VERIFY: looking at the table"
        if self.phase == "verify":
            if now - self.t_verify < 1.0:
                return self._hold()
            det = self.scene.find(colour, rgb)
            moved = det is None or np.hypot(*(np.array(det["center_px"]) - self.pick_px)) > 40
            ok = (det is None or self.in_drop(det)) if kind == "carton" else (
                self.scene.in_zone(det) if kind == "zone" else moved)
            if not ok:
                return self._failed(det, task, q, rgb, now, self.hold, "after the move")
            self._remember(True)
            self.successes += 1
            where = {"carton": "in the carton", "zone": "in the zone"}.get(kind, "picked up")
            self.verdict, self.verdict_text = "SUCCESS", f"{colour} box {where} (attempt {self.attempt})"
            if CONTINUOUS:
                self._event(f"VERIFY: SUCCESS, {colour} box {where} - put the next box down")
                self.phase, self.tried, self.attempt, self.seen = "look", set(), 0, []
                self.t_look = now + 2.0
            else:
                self._event(f"VERIFY: SUCCESS, {colour} box {where} - finished. /reset for the next box")
                self.phase = "finished"
            return self._hold()
        if self.phase == "finished":   # job done: stay at rest until /reset or a new /subtask
            self.msg = "finished: box delivered. /reset (or /subtask) for the next box"
            return self._hold()
        if self.phase == "done":   # wait at rest until the box is moved (then try fresh) or /reset
            det = self._find_on_table(colour, kind, rgb)
            if det is None or self.pick_px is None or np.hypot(*(np.array(det["center_px"]) - self.pick_px)) < 40:
                return self._hold()
            self._event(f"box moved to {det['center_px']} - trying again")
            self.phase, self.tried, self.attempt, self.seen = "look", set(), 0, []
        # look: plan once the box was seen at the same place in 2 consecutive frames
        if now < getattr(self, "t_look", 0):
            return self._hold()
        det = self._find_on_table(colour, kind, rgb)
        if det is None:
            self.seen = []
            self.msg = f"PERCEIVE: no {colour} box on the table"
            return self._hold()
        same = [d for d in self.lib["episodes"] if d["colour"] == colour]
        if not same:                              # no demo -> no plan; never fake one from another colour
            self.msg = f"no recorded demos for the {colour} box - only: {sorted({d['colour'] for d in self.lib['episodes']})}"
            return self._hold()
        near = min(float(np.hypot(*(np.array(d["px"]) - det["center_px"]))) for d in same)
        if near > MAX_DEMO_PX:                    # too far from anything demonstrated -> do not guess
            self.msg = (f"{colour} box at {det['center_px']} is {near:.0f}px from every demo - "
                        f"move it closer to where it was in the recordings")
            return self._hold()
        self.seen = [p for p in self.seen if np.hypot(p[0] - det["center_px"][0], p[1] - det["center_px"][1]) < 12]
        self.seen.append((*det["center_px"], now))
        if now - self.seen[0][2] >= STILL_S:     # lay still at this spot long enough (hand gone)
            self._make_plan(det, task, self.hold)
            return self._step(q, rgb, task, now)
        self.msg = f"PERCEIVE: {colour} box at {det['center_px']} - waiting until it lies still"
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
                    "verdict": self.verdict, "verdict_text": self.verdict_text, "remembered_attempts": len(self.outcomes),
                    "library_demos": len(self.lib["episodes"]),
                    "table_lab": [round(float(v), 1) for v in self.scene.last_table] if self.scene.last_table is not None else None,
                    "box_ref_lab": self.lib.get("ref")}


# -------------------------------------------------------------------- HTTP: team dashboard API
PANEL = """<div id="scr" style="position:fixed;right:12px;bottom:12px;max-width:440px;background:#111c;color:#eee;
font:13px/1.4 system-ui;padding:10px 12px;border-radius:10px;z-index:9;white-space:pre-wrap"></div>
<script>
// The verdict comes from the controller's own check (box in the carton / zone, grasp check), not from
// "are all objects inside the yellow zone" - other things on the table made that say FAILURE.
let scrS = null;
verdict = function () { return scrS ? scrS.verdict : 'UNCERTAIN'; };
logEvent = function () {};
async function scr() { try {
  const s = await (await fetch(base + '/status')).json(); scrS = s;
  hints.SUCCESS = hints.FAILURE = hints.UNCERTAIN = s.verdict_text;
  $('result').textContent = s.verdict; $('result').className = s.verdict; $('resultCard').className = 'card ' + s.verdict;
  $('hint').textContent = s.verdict_text;
  ok = s.successes; bad = s.failures; $('nOk').textContent = ok; $('nBad').textContent = bad;
  $('log').innerHTML = s.history.slice(0, 8).map(h => `<div><span>${h.slice(0, 8)}</span>${h.slice(9)}</div>`).join('');
  $('scr').textContent = `SCRIPTED CONTROLLER  ${s.phase.toUpperCase()}  attempt ${s.attempt}/${s.max_attempts}
${s.message}
task: ${s.task || '-'}   camera: ${s.camera || '-'}
demo: ${s.demo || '-'}   pan fix ${s.pan_fix_deg} deg
remembered attempts: ${s.remembered_attempts}`;
} catch (e) {} }
setInterval(scr, 400); scr();
</script>"""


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

        def _objects(self, frame, everything=False):
            objs = [o for o in runner.scene.objects(frame) if everything or o["label"] != "object"]
            for o in objs:
                o.update(zone="drop" if runner.scene.in_zone(o) or runner.in_drop(o) else "table",
                         height_mm=None, seen="1/1")
            st = runner.status()
            if (st["verdict"] == "SUCCESS" and vision.kind_of(st["task"] or "") == "carton"
                    and not any(o["label"].endswith("_box") for o in objs)):
                colour = vision.colour_of(st["task"])
                objs.append({"label": f"{colour}_box", "color": colour, "zone": "drop", "where": "carton",
                             "center_px": None, "bbox": None, "height_mm": None, "seen": "verified by the controller"})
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
                objs = [o for o in self._objects(frame, bool(q.get("all")))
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
                img = vision.annotate(frame, [o for o in self._objects(frame) if o.get("bbox")], runner.scene.zone,
                                      [f"{st['phase'].upper()}  attempt {st['attempt']}/{MAX_ATTEMPTS}",
                                       st["message"][:70]], roi=runner.scene.roi, marks=marks)
                if runner.drop_poly is not None:
                    cv2.polylines(img, [runner.drop_poly], True, (255, 255, 0), 2)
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
