"""Classic (non-learned) SO-101 controller behind the same remote-inference server as ACT/SmolVLA.

The team's traditional pipeline (MayssenThlija/The-agentics: PERCEIVE -> PLAN -> ACT -> VERIFY)
with the robot part filled in:
  PERCEIVE  the box in the fixed overhead camera, by measured Lab colour (scripted/vision.py);
            an attempt starts once it has lain still for STILL_S
  PLAN      the recorded demo whose box lay closest, turned towards the actual box with a pan model
            fitted on all demos; demos that already failed near this spot are avoided
            (data/scripted/library.pkl, memory in data/scripted/outcomes.json)
  ACT       stream that joint trajectory as action chunks; while approaching, follow the box if it is
            moved; once the arm turns to the carton, check the box came along, else stop and retry
  VERIFY    box in the carton (region learned from the demos) / in the yellow zone -> SUCCESS and stop;
            else retry with a different demo (MAX_ATTEMPTS), then glide back to rest and wait
/reset (or a new /subtask) on the robot side starts the next box.

  make scripted-server       Mac: $R rollout scripted "<task>"  with  -e ENDPOINT=tcp/<PC>:7448
  Dashboard (team UI + live annotated camera + controller state): http://<PC>:8000/
Env: SERVER_PORT (7448), HTTP_PORT (8000), SPEED (1.0), MAX_ATTEMPTS (2), MAX_PAN_FIX (20 deg),
     MAX_DEMO_PX (120), CONTINUOUS (0; 1 = after a success look for the next box), LIBRARY, CHUNK (20)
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

log = logging.getLogger("scripted")

# ---------------------------------------------------------------- robot contract
JOINTS = ("shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos")
SEMANTICS = "so101-degrees-gripper-percent-v1"
CAMS = ("front", "wrist")            # both are requested; the one that looks like the overhead view is used
FPS = 30.0
N = int(os.environ.get("CHUNK", 20))  # actions per chunk

# ---------------------------------------------------------------- behaviour
LIB = Path(os.environ.get("LIBRARY", "/data/scripted/library.pkl"))
OUTCOMES = LIB.parent / "outcomes.json"
SPEED = float(os.environ.get("SPEED", 1.0))
MAX_ATTEMPTS = int(os.environ.get("MAX_ATTEMPTS", 2))
MAX_PAN_FIX = float(os.environ.get("MAX_PAN_FIX", 20))       # deg the demo may be turned
MAX_DEMO_PX = float(os.environ.get("MAX_DEMO_PX", 120))      # box farther from every demo: do not try
CONTINUOUS = os.environ.get("CONTINUOUS", "0") == "1"
STILL_S = 0.6        # box must lie still this long before an attempt starts
MOVED_PX = 30        # during the approach: box seen this far from its planned spot -> re-plan
MISSED_PX = 35       # at the grasp check: box still within this of its spot -> the grasp missed
GONE_PX = 40         # box farther than this from where it was -> it left / was moved
NEAR_PX = 60         # outcome memory: attempts this close count as "the same spot"
MAX_JOINT_SPEED = 40  # deg/s for glides between poses


def demo_name(d):
    return f"{Path(d['root']).name}#{d['episode']}"


def dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def glide(start, end):
    """Smooth joint-space move between two poses at <= MAX_JOINT_SPEED."""
    n = int(np.clip(np.abs(end[:5] - start[:5]).max() / MAX_JOINT_SPEED * FPS, 8, 75))
    x = np.linspace(0, 1, n)
    return (start[None] + (end - start)[None] * (x * x * (3 - 2 * x))[:, None]).astype(np.float32)


def demo_trajectory(d, pan_fix):
    """The demo's commanded joints, turned by pan_fix until the box is lifted, idle start/end cut,
    time-scaled by SPEED. Also returns, in trajectory frames, when to check the grasp (arm turned
    > 12 deg towards the drop) and until when to follow the box (25 frames before the gripper closes)."""
    a0 = d["actions"]
    a, t, tc = a0.copy(), np.arange(len(a0)), d["t_close"]
    moving = np.where(np.abs(a0 - a0[0]).max(1) > 1.5)[0]
    t_start = max(0, int(moving[0]) - 3) if len(moving) else 0
    a[:, 0] += pan_fix * np.interp(t, [t_start, t_start + 20, tc + 10, tc + 45], [0, 1, 1, 0])
    away = np.where((t > tc + 10) & (np.abs(a0[:, 0] - a0[tc, 0]) > 12))[0]
    t_check = int(away[0]) if len(away) else min(len(a0) - 1, tc + 60)
    a = a[t_start:]
    active = np.where(np.abs(np.diff(a, axis=0)).max(1) > 0.3)[0]
    if len(active):
        a = a[: int(active[-1]) + 15]
    if SPEED != 1.0:
        src, dst = np.arange(len(a)), np.arange(0, len(a) - 1, SPEED)
        a = np.stack([np.interp(dst, src, a[:, j]) for j in range(6)], 1)
    return a, int((t_check - t_start) / SPEED), max(0, int((tc - 25 - t_start) / SPEED))


class ScriptedRunner:
    """A runner for lerobot's SessionWorker (capabilities, reset, predict, query) plus status() for HTTP."""

    def __init__(self, lib):
        self.lib = lib
        box_area = float(np.median([0.8 * d["bbox"][2] * d["bbox"][3] for d in lib["episodes"]]))
        self.scene = vision.Scene(lib["bg"], lib["roi"], lib.get("ref"), box_area)
        self.drop_poly = lib.get("drop_poly")
        self.lo, self.hi = lib["lo"] - 3, lib["hi"] + 3
        image = lambda c: FeatureSpec(f"observation.images.{c}", (480, 640, 3), "uint8", "rgb", (), f"rgb-{c}-v1")
        self.capabilities = PolicyCapabilities(
            modes=(ExecutionMode.CHUNK,), prediction_steps=N, execution_steps=N, action_interval=1 / FPS,
            features=(FeatureSpec("observation.state", (6,), "float32", "tensor", JOINTS, SEMANTICS),
                      *(image(c) for c in CAMS)),
            action_feature=FeatureSpec("action", (6,), "float32", "tensor", JOINTS, SEMANTICS))
        self.lock = threading.Lock()
        self.frame, self.frame_t, self.cam = None, 0.0, None
        self.history, self.successes, self.failures = [], 0, 0
        self.verdict, self.verdict_text = "UNCERTAIN", "no attempt yet"
        self.outcomes = json.loads(OUTCOMES.read_text()) if OUTCOMES.is_file() else []
        self.reset()

    # ================================================================ runner interface
    def reset(self, *, full=True):
        with self.lock:
            self.task = self.colour = self.kind = None
            self.hold = self.plan = self.pick_px = self.demo = self.demo_id = None
            self._new_box()
            self.pan_fix = self.t0 = self.t_look = 0.0
            self.t_check, self.t_lock, self.checked, self.moved = 0, 0, True, 0
            self.msg = "waiting for /start" if full else "paused"

    def predict(self, observation, *, mode=ExecutionMode.CHUNK, inference_delay=0, model_continuation=None,
                canonical_continuation=None, provenance=None):
        started = time.perf_counter()
        f = observation.features
        q = np.asarray(f["observation.state"], np.float32)
        imgs = {c: np.asarray(f[f"observation.images.{c}"]) for c in CAMS}
        cam = min(imgs, key=lambda c: self.scene.match(imgs[c]))
        now = time.monotonic()
        with self.lock:
            self.frame, self.frame_t, self.cam = imgs[cam], now, cam
            actions = self._step(q, imgs[cam], observation.task, now)
        return ActionChunk(
            model_actions=None, canonical_actions=torch.from_numpy(np.ascontiguousarray(actions, np.float32)),
            provenance=provenance or ActionProvenance(
                capture_time=observation.capture_time, task=observation.task,
                task_version=observation.task_version, observation_id=observation.observation_id),
            execution_steps=len(actions), server_durations={"policy": time.perf_counter() - started})

    def query(self, observation, *, kind, text):
        raise ValueError("The scripted controller has no text head.")

    def status(self):
        with self.lock:
            live = self.frame is not None
            return {"phase": self.phase, "message": self.msg, "task": self.task, "verdict": self.verdict,
                    "verdict_text": self.verdict_text, "attempt": self.attempt, "max_attempts": MAX_ATTEMPTS,
                    "demo": self.demo, "pan_fix_deg": round(self.pan_fix, 1), "successes": self.successes,
                    "failures": self.failures, "history": self.history, "remembered_attempts": len(self.outcomes),
                    "camera": self.cam, "camera_match": round(self.scene.match(self.frame), 1) if live else None,
                    "frame_age_s": round(time.monotonic() - self.frame_t, 2) if live else None,
                    "table_lab": None if self.scene.last_table is None else [round(float(v), 1) for v in self.scene.last_table],
                    "box_ref_lab": self.lib.get("ref"), "library_demos": len(self.lib["episodes"])}

    # ================================================================ perception helpers
    def in_drop(self, det, kind="carton"):
        """Box already delivered: inside the learned carton region (or the yellow zone for zone tasks)."""
        if det is None or det.get("center_px") is None:
            return False
        if kind == "zone":
            return self.scene.in_zone(det)
        return self.drop_poly is not None and cv2.pointPolygonTest(
            self.drop_poly, tuple(float(v) for v in det["center_px"]), False) >= 0

    def _box_on_table(self, rgb):
        det = self.scene.find(self.colour, rgb)
        return None if self.in_drop(det, self.kind) else det

    def _demo_distance(self, px):
        """Pixel distance from px to the nearest demo box of the task's colour (inf if none)."""
        return min((dist(d["px"], px) for d in self.lib["episodes"] if d["colour"] == self.colour), default=np.inf)

    # ================================================================ outcome memory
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
        """(failures, successes) of this demo for boxes near px."""
        near = [o["ok"] for o in self.outcomes if o["demo"] == demo_id and dist(o["px"], px) < NEAR_PX]
        return near.count(False), near.count(True)

    # ================================================================ planning
    def _choose_demo(self, px):
        eps = self.lib["episodes"]
        cands = ([d for d in eps if d["colour"] == self.colour and d["kind"] == self.kind]
                 or [d for d in eps if d["colour"] == self.colour] or eps)
        fresh = [d for d in cands if id(d) not in self.tried] or cands

        def cost(d):     # nearest box first; failed here before -> far back; worked here -> preferred
            fails, wins = self._record(demo_name(d), px)
            return dist(d["px"], px) + 150 * fails - 25 * wins

        return min(fresh, key=cost)

    def _start_attempt(self, det, pose, now, replan=False):
        px = det["center_px"]
        d = self._choose_demo(px)
        pan = lambda p: float(vision.pan_features(p[0], p[1]) @ self.lib["pan_coef"])
        self.pan_fix = float(np.clip(pan(px) - pan(d["px"]), -MAX_PAN_FIX, MAX_PAN_FIX))
        traj, t_check, t_lock = demo_trajectory(d, self.pan_fix)
        lead = glide(pose, traj[0])
        self.plan = np.clip(np.vstack([lead, traj, np.repeat(traj[-1:], 10, 0)]), self.lo, self.hi).astype(np.float32)
        self.t0, self.pick_px, self.phase = now, px, "act"
        self.t_check, self.t_lock = min(len(self.plan) - 1, len(lead) + t_check), len(lead) + t_lock
        self.checked, self.moved = False, 0
        if not replan:
            self.tried.add(id(d))
            self.attempt += 1
        self.demo_id = demo_name(d)
        fails, wins = self._record(self.demo_id, px)
        self.demo = (f"{self.demo_id} (box was {dist(d['px'], px):.0f}px away"
                     + (f", failed here {fails}x" if fails else "") + (f", worked here {wins}x" if wins else "") + ")")
        self.verdict, self.verdict_text = "UNCERTAIN", f"attempt {self.attempt}/{MAX_ATTEMPTS} running"
        self._event(f"{'RE-PLAN' if replan else 'ACT'} attempt {self.attempt}/{MAX_ATTEMPTS}: {self.colour} box at "
                    f"{px}, demo {self.demo}, pan fix {self.pan_fix:+.1f} deg, {len(self.plan) / FPS:.1f}s")

    def _fail(self, det, pose, now, where):
        """Remember the failure; retry with a different demo, or glide back to rest and wait."""
        self._remember(False)
        self.failures += 1
        if (self.attempt < MAX_ATTEMPTS and det is not None and not self.in_drop(det, self.kind)
                and self._demo_distance(det["center_px"]) <= MAX_DEMO_PX):
            self._event(f"FAILURE {where}: box still at {det['center_px']} - stop, retry with a different demo")
            self._start_attempt(det, pose, now)
            return
        self.verdict = "FAILURE"
        self.verdict_text = f"failed {where}, {self.attempt} attempts - move the box a bit or /reset to try again"
        self._event(f"FAILURE {where} after {self.attempt} attempts - back to rest, waiting")
        self.plan, self.t0, self.phase, self.checked = glide(pose, self.plan[-1]), now, "return", True

    # ================================================================ state machine
    def _event(self, text):
        self.msg = text
        self.history = ([time.strftime("%H:%M:%S ") + text] + self.history)[:12]
        log.info(text)

    def _new_box(self):
        self.phase, self.seen, self.tried, self.attempt = "look", [], set(), 0

    def _hold(self):
        return np.repeat(self.hold[None], N, 0)

    def _step(self, q, rgb, task, now):
        if task != self.task:                          # new instruction (/subtask): start over
            if self.task is not None:
                self._event(f"new task: {task}")
            self.task, self.colour, self.kind, self.plan = task, vision.colour_of(task), vision.kind_of(task), None
            self._new_box()
        if self.hold is None:
            self.hold = q.copy()
        for _ in range(4):                             # a phase may hand over to the next within one call
            actions = getattr(self, f"_phase_{self.phase}")(rgb, now)
            if actions is not None:
                return actions
        return self._hold()

    def _phase_look(self, rgb, now):
        """Wait for a box that lies still, within reach of the demos."""
        if now < self.t_look:
            return self._hold()
        det = self._box_on_table(rgb)
        if det is None:
            self.seen, self.msg = [], f"PERCEIVE: no {self.colour} box on the table"
            return self._hold()
        near = self._demo_distance(det["center_px"])
        if np.isinf(near):                             # never fake a plan from another colour's demos
            self.msg = f"no recorded demos for the {self.colour} box"
            return self._hold()
        if near > MAX_DEMO_PX:
            self.msg = (f"{self.colour} box at {det['center_px']} is {near:.0f}px from every demo - "
                        f"move it closer to where it was in the recordings")
            return self._hold()
        self.seen = [p for p in self.seen if dist(p, det["center_px"]) < 12] + [(*det["center_px"], now)]
        if now - self.seen[0][2] < STILL_S:
            self.msg = f"PERCEIVE: {self.colour} box at {det['center_px']} - waiting until it lies still"
            return self._hold()
        self._start_attempt(det, self.hold, now)
        return None

    def _phase_act(self, rgb, now):
        """Play the plan; follow a moved box during the approach; check the grasp when turning away."""
        s = int(round((now - self.t0) * FPS)) + 1
        pose = self.plan[min(s, len(self.plan) - 1)]
        if self.phase == "act" and s < self.t_lock:
            det = self._box_on_table(rgb)
            self.moved = self.moved + 1 if det is not None and dist(det["center_px"], self.pick_px) > MOVED_PX else 0
            if self.moved >= 2:                        # seen elsewhere twice in a row: it really moved
                self._event(f"box moved {self.pick_px} -> {det['center_px']} during the approach - re-planning")
                self._start_attempt(det, pose, now, replan=True)
                return None
        if self.phase == "act" and not self.checked and s >= self.t_check:
            self.checked = True
            det = self.scene.find(self.colour, rgb)
            if det is not None and dist(det["center_px"], self.pick_px) < MISSED_PX:
                self._fail(det, pose, now, "at the grasp (box did not come along)")
                return None
            self.msg = "CHECK: box left its spot - carrying it"
        if s < len(self.plan):
            seg = self.plan[s: s + N]
            return np.vstack([seg, np.repeat(self.plan[-1:], N - len(seg), 0)])
        self.hold = self.plan[-1].copy()
        if self.phase == "return":
            self.phase = "wait"
            return self._hold()
        self.phase, self.t_verify, self.msg = "verify", now, "VERIFY: looking at the table"
        return None

    _phase_return = _phase_act                          # glide home after the last failed attempt

    def _phase_verify(self, rgb, now):
        if now - self.t_verify < 1.0:                  # let the scene settle
            return self._hold()
        det = self.scene.find(self.colour, rgb)
        if self.kind == "carton":
            ok = det is None or self.in_drop(det)
        elif self.kind == "zone":
            ok = self.scene.in_zone(det)
        else:
            ok = det is None or dist(det["center_px"], self.pick_px) > GONE_PX
        if not ok:
            self._fail(det, self.hold, now, "after the move")
            return None
        self._remember(True)
        self.successes += 1
        where = {"carton": "in the carton", "zone": "in the zone"}.get(self.kind, "picked up")
        self.verdict, self.verdict_text = "SUCCESS", f"{self.colour} box {where} (attempt {self.attempt})"
        if CONTINUOUS:
            self._event(f"VERIFY: SUCCESS, {self.colour} box {where} - put the next box down")
            self._new_box()
            self.t_look = now + 2.0
        else:
            self._event(f"VERIFY: SUCCESS, {self.colour} box {where} - finished. /reset for the next box")
            self.phase = "finished"
        return self._hold()

    def _phase_finished(self, rgb, now):
        self.msg = "finished: box delivered. /reset (or /subtask) for the next box"
        return self._hold()

    def _phase_wait(self, rgb, now):
        """After the last failed attempt: stay at rest until the box is moved, then start fresh."""
        det = self._box_on_table(rgb)
        if det is None or self.pick_px is None or dist(det["center_px"], self.pick_px) < GONE_PX:
            return self._hold()
        self._event(f"box moved to {det['center_px']} - trying again")
        self._new_box()
        return None


# ==================================================================== HTTP: team dashboard API
PANEL = """<div id="scr" style="position:fixed;right:12px;bottom:12px;max-width:440px;background:#111c;color:#eee;
font:13px/1.4 system-ui;padding:10px 12px;border-radius:10px;z-index:9;white-space:pre-wrap"></div>
<script>
// Verdict and counters come from the controller's own checks (box in the carton / zone, grasp check),
// not from "are all objects inside the yellow zone".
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

    def jpeg(bgr, quality):
        return cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()

    def objects(frame, everything=False):
        """Boxes (or with everything=True all blobs) in the team's object format; zone 'drop' = delivered."""
        objs = [o for o in runner.scene.objects(frame) if everything or o["label"] != "object"]
        for o in objs:
            o.update(zone="drop" if runner.scene.in_zone(o) or runner.in_drop(o) else "table", height_mm=None, seen="1/1")
        st = runner.status()
        if (st["verdict"] == "SUCCESS" and vision.kind_of(st["task"] or "") == "carton"
                and not any(o["label"].endswith("_box") for o in objs)):     # inside the carton, out of sight
            colour = vision.colour_of(st["task"])
            objs.append({"label": f"{colour}_box", "color": colour, "zone": "drop", "where": "carton",
                         "center_px": None, "bbox": None, "height_mm": None, "seen": "verified by the controller"})
        return objs

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, body, ctype, code=200):
            self.send_response(code)
            for k, v in (("Content-Type", ctype), ("Access-Control-Allow-Origin", "*"),
                         ("Cache-Control", "no-store"), ("Content-Length", str(len(body)))):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(json.dumps(obj, indent=1).encode(), "application/json", code)

        def do_GET(self):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            with runner.lock:
                frame, age = runner.frame, time.monotonic() - runner.frame_t
            path = url.path
            if path == "/":
                self.send_response(302)
                self.send_header("Location", f"/dashboard?server=http://{self.headers.get('Host', 'localhost')}")
                return self.end_headers()
            if path == "/dashboard":
                return self._send(dashboard.read_text().replace("</body>", PANEL + "</body>").encode(),
                                  "text/html; charset=utf-8")
            if path == "/status":
                return self._json(runner.status())
            if path == "/health":
                return self._json({"camera_ok": frame is not None and age < 3, "background": True,
                                   "drop_zone_found": runner.drop_poly is not None or runner.scene.zone is not None,
                                   "frame_age_s": round(age, 2) if frame is not None else None,
                                   "controller": runner.status()["phase"]})
            if path in ("/objects", "/check_drop") and frame is None:
                return self._json({"objects": [], "in_drop": False, "count": 0})
            frame = runner.lib["bg"] if frame is None else frame
            if path == "/objects":
                return self._json({"time": time.time(), "objects": [
                    o for o in objects(frame, bool(q.get("all")))
                    if all(not q.get(k) or o[f] == q[k] for k, f in (("label", "label"), ("color", "color"), ("zone", "zone")))]})
            if path == "/check_drop":
                objs = [o for o in objects(frame) if o["zone"] == "drop" and (not q.get("label") or o["label"] == q["label"])]
                return self._json({"in_drop": bool(objs), "count": len(objs), "objects": objs})
            if path == "/raw.jpg":
                return self._send(jpeg(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), 95), "image/jpeg")
            if path == "/image.jpg":
                st = runner.status()
                img = vision.annotate(
                    frame, [o for o in objects(frame) if o.get("bbox")], runner.scene.zone,
                    [f"{st['phase'].upper()}  attempt {st['attempt']}/{MAX_ATTEMPTS}", st["message"][:70]],
                    roi=runner.scene.roi, marks=[(runner.pick_px, (0, 255, 0))] if runner.pick_px is not None else [],
                    polys=[(runner.drop_poly, (255, 255, 0))] if runner.drop_poly is not None else [])
                return self._send(jpeg(img, 75), "image/jpeg")
            self._json({"error": "unknown path", "endpoints": ["/", "/dashboard", "/status", "/health", "/objects",
                                                                "/check_drop", "/image.jpg", "/raw.jpg"]}, 404)

    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True, name="http").start()
    return srv


def main():
    init_logging()
    if not LIB.is_file():
        sys.exit(f"!! {LIB} missing: run  make scripted-library")
    with open(LIB, "rb") as f:
        lib = pickle.load(f)
    runner = ScriptedRunner(lib)
    port, http_port = os.environ.get("SERVER_PORT", "7448"), int(os.environ.get("HTTP_PORT", 8000))
    http_server(runner, http_port)
    worker = SessionWorker(runner, deployment="so101", artifact_identity=f"scripted:{LIB.stat().st_mtime_ns}",
                           semantics=SEMANTICS, action_deadline_s=10.0, idle_timeout_s=10.0)
    server = PolicyServer(worker, ZenohTransport(ZenohConfig(mode="peer", listen_endpoints=[f"tcp/0.0.0.0:{port}"])))
    tasks = sorted({d["task"] for d in lib["episodes"]})
    print(f">> scripted controller: {len(lib['episodes'])} demos, overhead camera '{lib['cam']}', tasks {tasks}")
    print(f">> dashboard: http://<this PC>:{http_port}/        policy server: tcp/0.0.0.0:{port}")
    print(f'>> on the Mac:  $R rollout scripted "{tasks[0]}"  (with -e ENDPOINT=tcp/<this PC>:{port}), then /start')
    sys.stdout.flush()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda s, _: server.stop(reason=signal.Signals(s).name))
    server.serve()


if __name__ == "__main__":
    main()
